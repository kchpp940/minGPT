"""
Tests for Trainer DataLoader configuration and dataset validation.
Tests only cover pure functions and dataset validation to avoid side effects.
"""
import unittest
from unittest.mock import MagicMock
import torch
from torch.utils.data import Dataset

from mingpt.trainer import (
    Trainer,
    DataLoaderConfig,
    resolve_device,
    get_dataloader_config,
)


class EmptyDataset(Dataset):
    def __len__(self):
        return 0

    def __getitem__(self, idx):
        raise IndexError("Empty dataset")


class TinyDataset(Dataset):
    def __init__(self, size=10):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return torch.tensor([0]), torch.tensor([0])


class TestResolveDevice(unittest.TestCase):
    def test_resolve_device_auto_cpu(self):
        with unittest.mock.patch('torch.cuda.is_available', return_value=False):
            self.assertEqual(resolve_device('auto'), 'cpu')

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
    def test_resolve_device_auto_cuda(self):
        self.assertEqual(resolve_device('auto'), 'cuda')

    def test_resolve_device_explicit_cpu(self):
        self.assertEqual(resolve_device('cpu'), 'cpu')

    def test_resolve_device_explicit_cuda(self):
        self.assertEqual(resolve_device('cuda'), 'cuda')

    def test_resolve_device_explicit_cuda_with_index(self):
        self.assertEqual(resolve_device('cuda:0'), 'cuda:0')
        self.assertEqual(resolve_device('cuda:1'), 'cuda:1')


class TestGetDataLoaderConfig(unittest.TestCase):
    def test_cpu_auto_config(self):
        config = get_dataloader_config('cpu')
        self.assertIsInstance(config, DataLoaderConfig)
        self.assertEqual(config.num_workers, 0)
        self.assertFalse(config.pin_memory)
        self.assertFalse(config.use_cuda)

    def test_cuda_auto_config(self):
        config = get_dataloader_config('cuda')
        self.assertIsInstance(config, DataLoaderConfig)
        self.assertEqual(config.num_workers, 4)
        self.assertTrue(config.pin_memory)
        self.assertTrue(config.use_cuda)

    def test_cuda_with_index_auto_config(self):
        config = get_dataloader_config('cuda:0')
        self.assertIsInstance(config, DataLoaderConfig)
        self.assertEqual(config.num_workers, 4)
        self.assertTrue(config.pin_memory)
        self.assertTrue(config.use_cuda)

    def test_custom_num_workers_cpu(self):
        config = get_dataloader_config('cpu', num_workers=2)
        self.assertEqual(config.num_workers, 2)
        self.assertFalse(config.pin_memory)
        self.assertFalse(config.use_cuda)

    def test_custom_num_workers_zero_cpu(self):
        config = get_dataloader_config('cpu', num_workers=0)
        self.assertEqual(config.num_workers, 0)
        self.assertFalse(config.pin_memory)

    def test_custom_num_workers_cuda(self):
        config = get_dataloader_config('cuda', num_workers=8)
        self.assertEqual(config.num_workers, 8)
        self.assertTrue(config.pin_memory)
        self.assertTrue(config.use_cuda)

    def test_pin_memory_independent_of_num_workers(self):
        config_cpu = get_dataloader_config('cpu', num_workers=4)
        self.assertFalse(config_cpu.pin_memory)

        config_cuda = get_dataloader_config('cuda', num_workers=0)
        self.assertTrue(config_cuda.pin_memory)


class TestTrainerDatasetValidation(unittest.TestCase):
    def _create_mock_model(self):
        model = MagicMock()
        model.to = MagicMock(return_value=model)
        return model

    def test_empty_dataset_raises_value_error(self):
        train_dataset = EmptyDataset()
        model = self._create_mock_model()

        trainer_config = Trainer.get_default_config()
        trainer_config.device = 'cpu'

        with self.assertRaises(ValueError) as context:
            Trainer(trainer_config, model, train_dataset)

        self.assertIn('empty', str(context.exception).lower())
        self.assertIn('dataset', str(context.exception).lower())

    def test_non_empty_dataset_passes_validation(self):
        train_dataset = TinyDataset(size=10)
        model = self._create_mock_model()

        trainer_config = Trainer.get_default_config()
        trainer_config.device = 'cpu'

        trainer = Trainer(trainer_config, model, train_dataset)
        self.assertEqual(trainer.device, 'cpu')
        model.to.assert_called_once_with('cpu')


class TestTrainerDataloaderConfigIntegration(unittest.TestCase):
    def _create_mock_model(self):
        model = MagicMock()
        model.to = MagicMock(return_value=model)
        return model

    def test_cpu_dataloader_config_in_trainer(self):
        train_dataset = TinyDataset(size=10)
        model = self._create_mock_model()

        trainer_config = Trainer.get_default_config()
        trainer_config.device = 'cpu'

        trainer = Trainer(trainer_config, model, train_dataset)

        self.assertEqual(trainer.num_workers, 0)
        self.assertFalse(trainer.pin_memory)
        self.assertFalse(trainer.use_cuda)

    def test_custom_num_workers_in_trainer(self):
        train_dataset = TinyDataset(size=10)
        model = self._create_mock_model()

        trainer_config = Trainer.get_default_config()
        trainer_config.device = 'cpu'
        trainer_config.num_workers = 2

        trainer = Trainer(trainer_config, model, train_dataset)

        self.assertEqual(trainer.num_workers, 2)
        self.assertFalse(trainer.pin_memory)

    def test_cuda_dataloader_config_in_trainer(self):
        train_dataset = TinyDataset(size=10)
        model = self._create_mock_model()

        trainer_config = Trainer.get_default_config()
        trainer_config.device = 'cuda'

        trainer = Trainer(trainer_config, model, train_dataset)

        self.assertEqual(trainer.num_workers, 4)
        self.assertTrue(trainer.pin_memory)
        self.assertTrue(trainer.use_cuda)


if __name__ == '__main__':
    unittest.main()
