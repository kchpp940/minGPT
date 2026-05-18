"""
Simple training loop; Boilerplate that could apply to any arbitrary neural network,
so nothing in this file really has anything to do with GPT specifically.
"""

import time
from collections import defaultdict

import torch
from torch.utils.data.dataloader import DataLoader
from mingpt.utils import CfgNode as CN, get_logger, get_device_info, get_model_num_params, format_params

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
        return C

    def __init__(self, config, model, train_dataset):
        self.config = config
        self.model = model
        self.optimizer = None
        self.train_dataset = train_dataset
        self.callbacks = defaultdict(list)
        self.logger = get_logger()

        # validate gradient_accumulation_steps
        if not isinstance(config.gradient_accumulation_steps, int) or config.gradient_accumulation_steps < 1:
            raise ValueError(f"gradient_accumulation_steps must be a positive integer, got {config.gradient_accumulation_steps}")

        # determine the device we'll train on
        if config.device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = config.device
        self.model = self.model.to(self.device)

        # log runtime info via the global logger
        num_params = get_model_num_params(self.model)
        self.logger.info(f"[Runtime] {get_device_info(self.device)}")
        self.logger.info(f"[Model] Total parameters: {format_params(num_params)}")
        self.logger.info(f"[Data] Train dataset size: {len(self.train_dataset)}")

        # variables that will be assigned to trainer class later for logging and etc
        self.iter_num = 0
        self.iter_time = 0.0
        self.iter_dt = 0.0

    def add_callback(self, onevent: str, callback):
        self.callbacks[onevent].append(callback)

    def set_callback(self, onevent: str, callback):
        self.callbacks[onevent] = [callback]

    def trigger_callbacks(self, onevent: str):
        for callback in self.callbacks.get(onevent, []):
            callback(self)

    def run(self):
        model, config = self.model, self.config

        self.logger.info("[Trainer] Starting training run...")

        # setup the optimizer
        self.optimizer = model.configure_optimizers(config)
        self.logger.info(f"[Trainer] Optimizer configured with lr={config.learning_rate}")

        # setup the dataloader
        train_loader = DataLoader(
            self.train_dataset,
            sampler=torch.utils.data.RandomSampler(self.train_dataset, replacement=True, num_samples=int(1e10)),
            shuffle=False,
            pin_memory=True,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
        )

        model.train()
        self.iter_num = 0
        self.iter_time = time.time()
        data_iter = iter(train_loader)
        grad_accum_steps = config.gradient_accumulation_steps
        self.logger.info(f"[Trainer] Gradient accumulation steps: {grad_accum_steps}")
        self.logger.info("[Trainer] Training loop ready, starting iterations...")

        while True:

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

        self.logger.info("[Trainer] Training completed successfully!")
        self.logger.info(f"[Trainer] Total iterations: {self.iter_num}")
