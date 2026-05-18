### adder

Train a GPT model to add n-digit numbers.

## Usage

After installing minGPT with `pip install -e .`, run from anywhere:

```bash
mingpt-adder
```

Or run as a module from the project root:

```bash
python -m projects.adder.adder
```

You can override config parameters via command line:

```bash
mingpt-adder --data.ndigit=3 --trainer.batch_size=128
```
