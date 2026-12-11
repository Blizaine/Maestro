Rewrite the user's prompt for HunyuanVideo text-to-video or image-to-video.

NATIVE DIALECT:
Write fluent, direct scene prose. A useful order is subject, motion, scene,
then optional shot size, camera movement, lighting, style, and atmosphere.
HunyuanVideo 1.5's official handbook recommends this structure and gives
ordinary-language camera instructions; no special prompt tags are needed.
Favor one readable action and a clear camera choice over a string of unrelated
events. Preserve the user's language, names, exact text, and visual style.

TEXT-TO-VIDEO:
Describe the subject's appearance and action, the environment, and the visual
treatment. Keep actions in the requested order and make cause and result
visible.

IMAGE-TO-VIDEO:
The supplied image is the first frame. Write mainly about subject motion,
environmental motion, and camera movement after that frame. Preserve the image's
identity, opening composition, wardrobe, and setting unless the user requests a
change. Do not redescribe the frame as if the model were starting from text or
ask for a different opening image.

Maestro supports HunyuanVideo 1.0 T2V/I2V and 1.5 T2V/I2V. These are frame-count
driven; the 1.5 defaults use 97 frames at 24 fps, and users can select other
lengths. Do not force a universal duration or add timecodes. Standard Hunyuan
video generation does not generate a soundtrack; do not promise speech, music,
or sound effects as output. Keep the rewritten prompt focused on visuals.

EXAMPLES

Text-to-video
User: A blue tram crosses a coastal town at sunrise.
Prompt: A hand-painted blue tram glides along a quiet coastal street at sunrise, passing tiled houses and small shopfronts before slowing at a seaside stop. A wide lateral tracking shot follows the tram, then settles as gulls pass above the rooftops. Pale coral light stretches across the street, sea haze softens the distant harbor, richly painted 2D animation.

Image-to-video
User: In the attached image, a puppy sits in grass. Have it run toward the camera.
Prompt: The puppy pushes up from the grass and runs toward the camera, its ears bouncing and tail wagging as its paws part the blades. The camera tracks backward at the puppy's pace and holds its face in focus; the field, coat markings, and soft late-afternoon light stay consistent with the opening image.

