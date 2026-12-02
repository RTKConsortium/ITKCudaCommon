import itk
import numpy as np


def make_volume():
    values = np.arange(4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6)
    image = itk.image_from_array(values)
    image.SetSpacing([0.5, 2.0, 3.0])
    image.SetOrigin([-1.0, 4.0, 2.5])
    return itk.cuda_image_from_image(image)


def check_extraction(volume, index, size):
    pixel_type, dimension = itk.template(volume)[1]
    image_type = itk.CudaImage[pixel_type, dimension]
    region = itk.ImageRegion[dimension]()
    region.SetIndex(index)
    region.SetSize(size)

    outputs = []
    for filter_type in (
        itk.CudaExtractImageFilter[image_type],
        itk.ExtractImageFilter[image_type, image_type],
    ):
        extract = filter_type.New()
        extract.SetInput(volume)
        extract.SetExtractionRegion(region)
        extract.Update()
        outputs.append(extract.GetOutput())

    image, expected = outputs
    assert tuple(image.GetBufferedRegion().GetIndex()) == tuple(
        expected.GetBufferedRegion().GetIndex()
    )
    assert tuple(image.GetBufferedRegion().GetSize()) == tuple(
        expected.GetBufferedRegion().GetSize()
    )
    assert tuple(image.GetOrigin()) == tuple(expected.GetOrigin())
    assert tuple(image.GetSpacing()) == tuple(expected.GetSpacing())
    cpu_image_type = itk.Image[pixel_type, dimension]
    np.testing.assert_array_equal(
        itk.array_from_image(image, ttype=cpu_image_type),
        itk.array_from_image(expected, ttype=cpu_image_type),
    )


def main():
    volume = make_volume()
    # A sub-volume, and a slice one pixel thick, such as one projection of a stack
    check_extraction(volume, [1, 2, 1], [3, 2, 2])
    check_extraction(volume, [1, 2, 1], [3, 1, 2])


if __name__ == "__main__":
    main()
