---
title: Image Quality Metrics - PSNR, SSIM, LPIPS, and FID Explained
description: Compare pixel-based, structural, perceptual, and distribution-based image metrics, and learn which one fits compression, restoration, and image generation.
---

"Which image looks better?" is easy for a person and surprisingly hard for a formula. Different metrics answer different questions, and using the wrong one can reward blurry or unrealistic results.

## Two Kinds of Metric

- **Full-reference metrics** compare an image with the correct original. They suit compression, denoising, and super-resolution. PSNR, SSIM, and LPIPS belong here.
- **Distribution metrics** compare a set of generated images with a set of real ones, with no matching pairs. They suit image generation. FID belongs here.

## PSNR

Peak signal-to-noise ratio is based on the average squared difference between pixels, expressed in decibels. Higher is better. It is fast and well defined, but it treats all errors alike: a tiny shift of the whole image, which nobody would notice, can lower it sharply, and a blurry image can score well.

## SSIM

The structural similarity index compares brightness, contrast, and local structure in small windows. The highest value is 1, for identical images. It usually agrees with human judgment better than PSNR, but it is still sensitive to small shifts and rotations.

```python
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

rng = np.random.default_rng(0)
original = np.tile(np.linspace(0, 255, 64), (64, 1)).astype(np.uint8)
noisy = np.clip(original + rng.normal(0, 15, original.shape), 0, 255).astype(np.uint8)

print(peak_signal_noise_ratio(original, noisy, data_range=255))
print(structural_similarity(original, noisy, data_range=255))
```

Set `data_range` explicitly. A wrong value gives a believable but incorrect score.

## LPIPS

Learned perceptual image patch similarity compares the internal features of a pretrained neural network instead of raw pixels, with weights fitted to human judgments. Lower is better. It punishes blur that PSNR tolerates, which makes it popular for super-resolution and image editing.

## FID

Fréchet inception distance passes real and generated images through a pretrained Inception network, then compares the mean and covariance of the two groups of features. Lower is better. It reflects both quality and variety.

FID needs care:

- It is **biased by sample size**, so only compare results that use the same number of images. Tens of thousands are typical.
- Resizing and file compression settings change the score.
- It says nothing about whether an image matches its text prompt. Use a text-image score such as CLIPScore for that.

## Choosing a Metric

| Task | Useful metrics |
| --- | --- |
| Compression, denoising | PSNR and SSIM |
| Super-resolution, restoration | PSNR or SSIM together with LPIPS |
| Unconditional image generation | FID |
| Text-to-image generation | FID, a text-image score, and human ratings |

There is a known tension here: methods tuned for the best PSNR tend to look soft, and methods tuned to look sharp tend to score lower on PSNR. Reporting one metric of each kind shows the trade-off. Always look at the images too, including the worst cases.

## Related Topics

See [image super-resolution](image-super-resolution) and [image inpainting](image-inpainting-techniques) for tasks that use these metrics, and [text-to-image generation](../generative-ai/text-to-image-generation) for generated images.
