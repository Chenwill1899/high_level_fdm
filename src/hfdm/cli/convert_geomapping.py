from __future__ import annotations

import argparse
import json
from pathlib import Path

from hfdm.adapters.geomapping import GeomappingConversionConfig, convert_geomapping_dataset
from hfdm.common.config import add_config_arg, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Geomapping_ros2 data1 episodes to H-FDM Episode .npz files.")
    add_config_arg(parser)
    parser.add_argument("--input-root", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg.get("data", {})
    convert_cfg = cfg.get("geomapping", {})
    input_root = Path(args.input_root or data_cfg["geomapping_root"])
    output_dir = Path(args.output_dir or data_cfg["raw_dir"])
    summary = convert_geomapping_dataset(
        input_root,
        output_dir,
        config=GeomappingConversionConfig(
            map_size=int(convert_cfg.get("map_size", cfg["model"].get("map_size", 64))),
            dt=float(data_cfg.get("dt", convert_cfg.get("dt", 0.1))),
            resample_to_dt=bool(convert_cfg.get("resample_to_dt", False)),
            map_layer=str(convert_cfg.get("map_layer", "reward_cost")),
            map_max_age_s=float(convert_cfg.get("map_max_age_s", 0.75)),
            map_max_cost=float(convert_cfg.get("map_max_cost", 100.0)),
            collision_threshold=float(convert_cfg.get("collision_threshold", 0.95)),
            high_cost_threshold=float(convert_cfg.get("high_cost_threshold", 0.65)),
            untraversable_threshold=float(convert_cfg.get("untraversable_threshold", 0.85)),
            history_len=int(data_cfg.get("history_len", 10)),
            horizon=int(data_cfg.get("horizon", 25)),
        ),
        limit=args.limit,
        dry_run=bool(args.dry_run),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
