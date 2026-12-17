import argparse
from .prepare_data import prepare_data
from .train import train
from .evaluate import evaluate
from .inference import predict_image

def main():
    p=argparse.ArgumentParser(prog="pneumonia"); sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("prepare-data"); a.add_argument("--data-dir",required=True)
    a.add_argument("--output-dir",default="data/processed"); a.add_argument("--val-size",type=float,default=.15)
    a.add_argument("--seed",type=int,default=42)
    a=sub.add_parser("train"); a.add_argument("--config",default="configs/default.yaml")
    a.add_argument("--data-dir",default="data/processed"); a.add_argument("--model",choices=["cnn","vgg16"],default="cnn")
    a.add_argument("--output-dir",default="artifacts")
    a=sub.add_parser("evaluate"); a.add_argument("--model-path",required=True)
    a.add_argument("--data-dir",default="data/processed"); a.add_argument("--output-dir",default="reports/evaluation")
    a.add_argument("--threshold",type=float,default=.5)
    a=sub.add_parser("predict"); a.add_argument("--model-path",required=True); a.add_argument("--image",required=True)
    a.add_argument("--threshold",type=float,default=.5)
    x=p.parse_args()
    if x.command=="prepare-data": print(prepare_data(x.data_dir,x.output_dir,x.val_size,x.seed))
    elif x.command=="train": print(train(x.config,x.data_dir,x.model,x.output_dir))
    elif x.command=="evaluate": print(evaluate(x.model_path,x.data_dir,x.output_dir,x.threshold))
    else: print(predict_image(x.model_path,x.image,threshold=x.threshold))

if __name__=="__main__": main()
