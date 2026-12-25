# Models for AmazingPhoto

Files the Android app AmazingPhoto downloads when "search by description" or "people" is switched on. They run on the phone; no photo is sent anywhere. The files are attached to the [releases](../../releases).

| File | What it is |
|---|---|
| `siglip2-b32-256-vision-q4.onnx` | Image encoder, 4-bit weights. Unchanged copy of `onnx/vision_model_q4.onnx` |
| `siglip2-b32-256-text-vi-en-int8.onnx` | Text encoder, 8-bit weights. **Changed:** only the embeddings of 110,606 of the 256,000 tokens are kept (lower-case Latin and Vietnamese letters, digits, punctuation, bytes) |
| `siglip2-vocab-vi-en.txt` | The kept tokens, one per line. The line number (from 0) is the token id |

### People (release `faces-v1`)
| File | What it is |
|---|---|
| `yunet-2026may.onnx` | YuNet, finds faces and five points on each. Unchanged copy of `face_detection_yunet_2026may.onnx` |
| `sface-2021dec-fp16.onnx` | SFace, turns a face into 128 numbers. **Changed:** weights stored with 16 instead of 32 bits and no longer listed as inputs ([`halve_weights.py`](halve_weights.py)); results are the same to 5 digits |

## Where they come from
- Original model: [google/siglip2-base-patch32-256](https://huggingface.co/google/siglip2-base-patch32-256) by Google, Apache License 2.0. Paper: [SigLIP 2](https://huggingface.co/papers/2502.14786).
- Converted to ONNX by [onnx-community](https://huggingface.co/onnx-community/siglip2-base-patch32-256-ONNX).
- The text encoder was reduced with [`prune_text_model.py`](prune_text_model.py).
- YuNet by Shiqi Yu, MIT License ([LICENSE-YuNet](LICENSE-YuNet)), from [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet).
- SFace by Yaoyao Zhong and others, converted by Chengrui Wang, Apache License 2.0, from [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface). OpenCV Zoo does not say which photos this file was trained with; the code of its authors names CASIA-WebFace, VGGFace2 and MS1MV2.

This is not an official Google product, and Google does not endorse it.

## Use
- Image: RGB resized to 256×256 without cropping, values from -1 to 1, shape `[n, 3, 256, 256]`. Output `pooler_output`.
- Text: lower case, spaces as `▁`, then merge the neighbouring pair whose joined text has the lowest id until none is left; add `<eos>` (1) and fill with 0 up to exactly 64. Output `pooler_output`.
- Compare by the cosine of both outputs.

Licensed under the Apache License 2.0, see [LICENSE](LICENSE), but for YuNet (MIT). Checksums: [SHA256SUMS](SHA256SUMS).
