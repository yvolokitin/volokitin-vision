"""Use field.pt, street_4k.jpg and street_8k.jpg in the working directory."""
from volokitin_vision import load_model

model = load_model("field", checkpoint="field.pt")
people = model.predict("street_4k.jpg", classes=["person"])
scene = model.predict("street_8k.jpg", classes=["person", "bicycle", "car"])
everything = model.predict("street_4k.jpg")
people.save_json("people.json")
scene.save_overlay("scene.jpg")
scene.save_coco("scene.coco.json", image_id=8)
everything.save_json("all.json")
