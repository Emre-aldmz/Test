from sdks.novavision.src.helper.package import PackageHelper
from capsules.ShelfGuard.src.models.PackageModel import (
    PackageModel, PackageConfigs, ConfigExecutor, ShelfGuardExecutor, ShelfGuardResponse, ShelfGuardOutputs,
    OutputImage, OutputDetections, OutputAlarms, OutputROI,
)


def build_response(context):
    outputs = ShelfGuardOutputs(
        outputImage=OutputImage(value=context.image),
        outputDetections=OutputDetections(value=context.detections),
        outputAlarms=OutputAlarms(value=context.alarms),
        outputROI=OutputROI(value=context.output_roi),
    )
    executor = ConfigExecutor(value=ShelfGuardExecutor(value=ShelfGuardResponse(outputs=outputs)))
    package = PackageHelper(packageModel=PackageModel, packageConfigs=PackageConfigs(executor=executor))
    return package.build_model(context)
