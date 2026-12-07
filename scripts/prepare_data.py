"""Task 1: record the environment and prepare the fixed data split."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts._common import parser, execute
from src.data import Data
from src.utils import environment, write_json


def prepare(cfg):
    env = environment(cfg)
    data = Data(cfg)
    result = dict(task="prepare_data", mode=cfg.mode, train_images=len(data.train),
                  validation_images=len(data.val), split_id=data.split_id, hardware_id=env["hardware_id"])
    write_json(cfg.root / "data-prepared.json", result)
    return result


if __name__ == "__main__":
    p = parser(__doc__)
    execute(p, p.parse_args(), prepare)
