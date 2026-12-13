"""Train a single epoch with my_dataset/{train,valid} and save the complete detector."""
from volokitin_vision import VVHiResSmall

model = VVHiResSmall(pretrained=True, device="auto")
run = model.train(dataset="my_dataset", epochs=1, output_dir="my_run")
restored = VVHiResSmall.from_checkpoint(run.checkpoint, device="auto")
result = restored.predict("unseen_8k.jpg")
result.save_json("predictions.json")
