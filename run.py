"""Command-line entry point; no model weights, network, or GPU required."""
import argparse
from datetime import datetime
from pathlib import Path
import numpy as np
from zsad_codec.codec import encode_map, decode_map
from zsad_codec.experiment import run_experiment


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    experiment=sub.add_parser("experiment")
    experiment.add_argument("--config",default=str(Path(__file__).parent/"configs/demo.json"))
    experiment.add_argument("--output",default="runs/"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    encode=sub.add_parser("encode")
    encode.add_argument("input");encode.add_argument("output")
    encode.add_argument("--bits",type=int,choices=[4,8],default=4)
    encode.add_argument("--thresholds",type=float,nargs="+",default=[.37])
    decode=sub.add_parser("decode")
    decode.add_argument("input");decode.add_argument("output")
    args=parser.parse_args()
    if args.command=="experiment":
        run_experiment(args.config,args.output)
    elif args.command=="encode":
        result=encode_map(np.load(args.input,allow_pickle=False),args.output,args.thresholds,args.bits)
        print(result)
    else:
        scores,thresholds=decode_map(args.input)
        Path(args.output).parent.mkdir(parents=True,exist_ok=True)
        np.save(args.output,scores,allow_pickle=False)
        print("Registered float32 thresholds:",thresholds)


if __name__=="__main__":
    main()
