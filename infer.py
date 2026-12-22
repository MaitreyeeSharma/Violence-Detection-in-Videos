import argparse,json
from video_analysis.inference import predict
if __name__=="__main__":
    p=argparse.ArgumentParser(description="Score a local consented clip using compatible checkpoints")
    p.add_argument("video");p.add_argument("--features",required=True);p.add_argument("--classifier",required=True);p.add_argument("--threshold",type=float,required=True);a=p.parse_args()
    if not 0<=a.threshold<=1:p.error("Threshold must be in [0,1]")
    score=predict(a.video,a.features,a.classifier)
    print(json.dumps({"score":score,"threshold":a.threshold,"positive":score>=a.threshold,"note":"Research prototype; human review required"}))
