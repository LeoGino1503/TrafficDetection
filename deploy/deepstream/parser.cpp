#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
#include "nvdsinfer_custom_impl.h"

extern "C" bool NvDsInferParseVehicles(
    const std::vector<NvDsInferLayerInfo>& outputs, const NvDsInferNetworkInfo& input,
    const NvDsInferParseDetectionParams& params, std::vector<NvDsInferObjectDetectionInfo>& objects
) {
    const auto layer = std::find_if(outputs.begin(), outputs.end(), [](const auto& value) {
        return value.layerName && std::strcmp(value.layerName, "output0") == 0;
    });
    if (layer == outputs.end() || !layer->buffer || layer->dataType != FLOAT ||
        layer->inferDims.numElements != 300 * 6 || layer->inferDims.numDims < 2 ||
        layer->inferDims.d[layer->inferDims.numDims - 1] != 6) {
        return false;
    }
    const auto* row = static_cast<const float*>(layer->buffer);
    for (int i = 0; i < 300; ++i, row += 6) {
        if (!std::all_of(row, row + 6, [](float v) { return std::isfinite(v); })) continue;
        const float label = row[5];
        if (label != 1 && label != 2 && label != 3 && label != 5 && label != 7) continue;
        const auto id = static_cast<unsigned int>(label);
        if (id >= params.perClassPreclusterThreshold.size() ||
            row[4] < params.perClassPreclusterThreshold[id]) continue;
        const auto x1 = std::clamp(row[0], 0.0F, static_cast<float>(input.width));
        const auto y1 = std::clamp(row[1], 0.0F, static_cast<float>(input.height));
        const auto x2 = std::clamp(row[2], 0.0F, static_cast<float>(input.width));
        const auto y2 = std::clamp(row[3], 0.0F, static_cast<float>(input.height));
        if (x2 <= x1 || y2 <= y1) continue;
        NvDsInferObjectDetectionInfo box{};
        box.classId = id;
        box.left = x1;
        box.top = y1;
        box.width = x2 - x1;
        box.height = y2 - y1;
        box.detectionConfidence = row[4];
        objects.push_back(box);
    }
    return true;
}

CHECK_CUSTOM_PARSE_FUNC_PROTOTYPE(NvDsInferParseVehicles);
