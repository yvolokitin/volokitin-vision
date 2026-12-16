"""Fine-tune field.pt on my_dataset/{train,valid} and test on unseen_8k.jpg."""
from volokitin_vision import load_model

model = load_model("field", checkpoint="field.pt")
run = model.train(dataset="my_dataset", epochs=1, batch_size=2, output_dir="my_run")
restored = load_model("field", checkpoint=run.checkpoint)
result = restored.predict("unseen_8k.jpg")
result.save_json("predictions.json")
