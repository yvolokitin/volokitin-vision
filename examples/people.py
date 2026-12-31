"""Use field.pt, street_4k.jpg and street_8k.jpg in the working directory.

Each call reads one 640 x 640 view of the whole image. In an 8K frame a
24-pixel person shrinks to two pixels. Pass mode="tiled" to add crops at
the original resolution. Tiled quality is unverified for v0.5.0.
"""
from volokitin_vision import load_model

model = load_model("field", checkpoint="field.pt")
people = model.predict("street_4k.jpg", classes=["person"])
scene = model.predict("street_8k.jpg", classes=["person", "bicycle", "car"])
everything = model.predict("street_4k.jpg")
people.save_json("people.json")
scene.save_overlay("scene.jpg")
scene.save_coco("scene.coco.json", image_id=8)
everything.save_json("all.json")
