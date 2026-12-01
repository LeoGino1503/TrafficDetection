#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>

#include "nvdsinfer_custom_impl.h"

extern "C" bool NvDsInferParseYolo26(
    const std::vector<NvDsInferLayerInfo>& layers,
    const NvDsInferNetworkInfo& network,
    const NvDsInferParseDetectionParams& params,
    std::vector<NvDsInferParseObjectInfo>& objects)
{
    constexpr unsigned int columns = 6; // x1, y1, x2, y2, confidence, class
    const auto layer = std::find_if(layers.begin(), layers.end(), [](const auto& output) {
        return output.layerName && std::strcmp(output.layerName, "output0") == 0;
    });

    objects.clear();
    if (layer == layers.end() || !layer->buffer || layer->dataType != FLOAT ||
        layer->inferDims.numDims != 2 || layer->inferDims.d[1] != columns) {
        std::cerr << "YOLO26 requires FP32 output0 with per-image shape [N, 6]\n";
        return false;
    }

    const auto* row = static_cast<const float*>(layer->buffer);
    const auto& thresholds = params.perClassPreclusterThreshold;
    const auto classCount = std::min<std::size_t>(params.numClassesConfigured, thresholds.size());
    const auto width = static_cast<float>(network.width);
    const auto height = static_cast<float>(network.height);

    for (unsigned int i = 0; i < layer->inferDims.d[0]; ++i, row += columns) {
        if (!std::all_of(row, row + columns, [](float value) { return std::isfinite(value); }) ||
            row[5] < 0 || row[5] >= static_cast<float>(classCount) ||
            std::trunc(row[5]) != row[5]) {
            continue;
        }
        const auto classId = static_cast<unsigned int>(row[5]);
        if (row[4] < thresholds[classId]) {
            continue;
        }

        NvDsInferParseObjectInfo box{};
        box.classId = classId;
        box.detectionConfidence = row[4];
        box.left = std::clamp(row[0], 0.0f, width);
        box.top = std::clamp(row[1], 0.0f, height);
        box.width = std::clamp(row[2], 0.0f, width) - box.left;
        box.height = std::clamp(row[3], 0.0f, height) - box.top;
        if (box.width > 0 && box.height > 0) {
            objects.push_back(box);
        }
    }
    return true;
}

CHECK_CUSTOM_PARSE_FUNC_PROTOTYPE(NvDsInferParseYolo26);
