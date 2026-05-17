"""
Simple training loop; Boilerplate that could apply to any arbitrary neural network,
so nothing in this file really has anything to do with GPT specifically.
"""

import os
import random
import time
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data.dataloader import DataLoader
from torch.utils.data.sampler import RandomSampler
from mingpt.utils import CfgNode as CN

class Trainer:

    @staticmethod
    def get_default_config():
        C = CN()
        # device to train on
        C.device = 'auto'
        # dataloder parameters
        C.num_workers = 4
        # optimizer parameters
        C.max_iters = None
        C.batch_size = 64
        C.learning_rate = 3e-4
        C.betas = (0.9, 0.95)
        C.weight_decay = 0.1 # only applied on matmul weights
        C.grad_norm_clip = 1.0
        C.gradient_accumulation_steps = 1
        # checkpoint
        C.resume_from = None
        C.ckpt_path = None
        return C

    def __init__(self, config, model, train_dataset):
        self.config = config
        self.model = model
        self.optimizer = None
        self.train_dataset = train_dataset
        self.callbacks = defaultdict(list)

        # validate gradient_accumulation_steps
        if not isinstance(config.gradient_accumulation_steps, int) or config.gradient_accumulation_steps < 1:
            raise ValueError(f"gradient_accumulation_steps must be a positive integer, got {config.gradient_accumulation_steps}")

        # determine the device we'll train on
        if config.device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = config.device
        self.model = self.model.to(self.device)
        print("running on device", self.device)

        # variables that will be assigned to trainer class later for logging and etc
        self.iter_num = 0
        self.iter_time = 0.0
        self.iter_dt = 0.0
        self.best_val_metric = None
        # initial RNG state at the start of training (saved in checkpoint for correct resumption)
        self._initial_rng_state = None

    def add_callback(self, onevent: str, callback):
        self.callbacks[onevent].append(callback)

    def set_callback(self, onevent: str, callback):
        self.callbacks[onevent] = [callback]

    def trigger_callbacks(self, onevent: str):
        for callback in self.callbacks.get(onevent, []):
            callback(self)

    def save_checkpoint(self, ckpt_path=None):
        if self._initial_rng_state is None:
            raise RuntimeError("save_checkpoint() called before training started. Call run() first.")
        if ckpt_path is None:
            ckpt_path = self.config.ckpt_path
        if ckpt_path is None:
            raise ValueError("ckpt_path must be provided either as argument or in config.ckpt_path")
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'iter_num': self.iter_num,
            'best_val_metric': self.best_val_metric,
            'initial_rng_state': self._initial_rng_state,
        }
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        torch.save(checkpoint, ckpt_path)

    def load_checkpoint(self, ckpt_path):
        checkpoint = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        if self.optimizer is not None:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.iter_num = checkpoint['iter_num']
        self.best_val_metric = checkpoint.get('best_val_metric', None)
        self._initial_rng_state = checkpoint.get('initial_rng_state', None)
        return checkpoint

    def _get_rng_state(self):
        return {
            'python': random.getstate(),
            'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }

    def _set_rng_state(self, state):
        if 'python' in state:
            random.setstate(state['python'])
        if 'numpy' in state:
            np.random.set_state(state['numpy'])
        if 'torch' in state:
            torch.set_rng_state(state['torch'])
        if 'torch_cuda' in state and state['torch_cuda'] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state['torch_cuda'])

    def _build_train_loader(self):
        sampler = RandomSampler(self.train_dataset, replacement=True, num_samples=int(1e10))
        return DataLoader(
            self.train_dataset,
            sampler=sampler,
            shuffle=False,
            pin_memory=True,
            batch_size=self.config.batch_size,
            num_workers=self.config.num_workers,
        )

    def run(self):
        model, config = self.model, self.config

        # setup the optimizer
        self.optimizer = model.configure_optimizers(config)

        # resume from checkpoint if specified
        start_iter = 0
        if config.resume_from is not None and os.path.exists(config.resume_from):
            print(f"resuming from checkpoint: {config.resume_from}")
            self.load_checkpoint(config.resume_from)
            start_iter = self.iter_num
            print(f"resumed from iter {start_iter}")

        # capture initial RNG state BEFORE creating the DataLoader
        # if resuming, use the saved initial state; otherwise, capture current state
        if self._initial_rng_state is not None:
            self._set_rng_state(self._initial_rng_state)
        else:
            self._initial_rng_state = self._get_rng_state()

        # now build the DataLoader with the correct initial RNG state
        train_loader = self._build_train_loader()
        data_iter = iter(train_loader)

        model.train()
        self.iter_num = 0
        self.iter_time = time.time()
        grad_accum_steps = config.gradient_accumulation_steps

        while True:

            # skip batches until we reach start_iter
            if self.iter_num < start_iter:
                for _ in range(grad_accum_steps):
                    try:
                        next(data_iter)
                    except StopIteration:
                        data_iter = iter(train_loader)
                        try:
                            next(data_iter)
                        except StopIteration:
                            break
                self.iter_num += 1
                continue

            # reset accumulators for this iteration
            micro_step_count = 0
            self.loss = 0.0

            # accumulate gradients over up to grad_accum_steps micro-batches
            for micro_step in range(grad_accum_steps):

                # fetch the next batch (x, y) and re-init iterator if needed
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(train_loader)
                    try:
                        batch = next(data_iter)
                    except StopIteration:
                        # dataset is empty, cannot proceed
                        break

                batch = [t.to(self.device) for t in batch]
                x, y = batch

                # forward the model
                logits, loss = model(x, y)

                # scale loss by gradient accumulation steps for mathematical equivalence
                # with a single large batch. Always divide by grad_accum_steps
                # regardless of actual micro_step_count to maintain correct gradient scaling.
                loss = loss / grad_accum_steps

                # backprop
                loss.backward()

                # accumulate unscaled loss for logging
                self.loss += loss.detach() * grad_accum_steps
                micro_step_count += 1

            # if no batches were processed, try to restart the iterator
            if micro_step_count == 0:
                data_iter = iter(train_loader)
                continue

            # average loss over actual micro-steps for logging
            self.loss = self.loss / micro_step_count

            # clip gradients and update parameters
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_norm_clip)
            self.optimizer.step()
            model.zero_grad(set_to_none=True)

            self.trigger_callbacks('on_batch_end')
            self.iter_num += 1
            tnow = time.time()
            self.iter_dt = tnow - self.iter_time
            self.iter_time = tnow

            # termination conditions
            if config.max_iters is not None and self.iter_num >= config.max_iters:
                break
