# Frame alignment

The comparison uses the part of the input that the service received after a
deterministic resize and crop. We keep motion introduced by the editor in the
measurement. Estimating a transformation from the two images and undoing it would
also remove geometric changes that EditGC is designed to detect.

## Known service crops

For Nano Banana Pro, the benchmark accounts for an input resized to cover a fixed
output size and cropped about the center. The [alignment code](../src/gconbench/data/alignment.py)
derives the box from the two image sizes. It applies the rule only to the
configured provider and checks the aspect ratio. A larger change in framing
cannot be explained by that rule.

## Exact alignment

A crop boundary can fall between input pixels. Rounding just the input creates
a small relative zoom. The input field `crop` selects whole pixels within the
retained region. The output field `resample_box` identifies the corresponding
fractional box. The loader resamples that output box once with Lanczos interpolation.

Both boxes are expressed in pixel-edge coordinates. The original files stay
unchanged. The [schema](schema.md) rejects an output resampling box without an input
crop and rejects crops on pairs with ground-truth geometry in the original frame.
The [alignment script](../scripts/align_service_crops.py) records the correction
in the manifest.
