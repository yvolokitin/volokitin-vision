"""Run from a directory containing street_4k.jpg and street_8k.jpg."""
from volokitin_vision import VVHiResSmall

model = VVHiResSmall(pretrained=True, device="auto")
people = model.predict("street_4k.jpg", classes=["person"])
scene = model.predict("street_8k.jpg", classes=["person", "bicycle", "car"])
everything = model.predict("street_4k.jpg")
people.save_json("people.json")
scene.save_overlay("scene.jpg")
scene.save_coco("scene.coco.json", image_id=8)
everything.save_json("all.json")
