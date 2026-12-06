//*****************************************************************************
// Copyright 2025 Intel Corporation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//*****************************************************************************

#include "servable.hpp"

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/port/rapidjson_document.hpp"
#include "src/port/rapidjson_stringbuffer.hpp"
#include "src/port/rapidjson_writer.hpp"

#include "../../../config.hpp"
#include "../../../logging.hpp"
#include "../../../tokenize/tokenize_parser.hpp"
#include "../../text_utils.hpp"

namespace ovms {

void VisualLanguageModelServable::logPerfMetrics(ov::genai::VLMPerfMetrics& perfMetrics) {
    const size_t inputTokenCount = perfMetrics.get_num_input_tokens();
    const size_t outputTokenCount = perfMetrics.get_num_generated_tokens();
    const double prepareEmbeddingsTimeMs = perfMetrics.get_prepare_embeddings_duration().mean;
    // Continuous batching starts request timing after embeddings preparation.
    const double llmTtftMs = perfMetrics.get_ttft().mean;
    const double ttftMs = llmTtftMs + prepareEmbeddingsTimeMs;
    const double prefillSpeedTps = calculatePrefillSpeed(inputTokenCount, llmTtftMs);

    SPDLOG_LOGGER_DEBUG(
        llm_calculator_logger,
        "Request processing metrics | input_token_count: {} | output_token_count: {} | total_token_count: {} | prepare_embeddings_time_ms: {:.3f} | llm_ttft_ms: {:.3f} | ttft_ms: {:.3f} | prefill_speed_tps: {:.3f} | image_slice_count: {}",
        inputTokenCount,
        outputTokenCount,
        inputTokenCount + outputTokenCount,
        prepareEmbeddingsTimeMs,
        llmTtftMs,
        ttftMs,
        prefillSpeedTps,
        perfMetrics.get_total_image_slice_count());
}

absl::Status VisualLanguageModelServable::addRequestToPipeline(std::shared_ptr<ContinuousBatchingServableExecutionContext>& executionContext) {
    auto vlmExecutionContext = std::static_pointer_cast<VisualLanguageModelServableExecutionContext>(executionContext);
    vlmExecutionContext->generationHandle = properties->pipeline->add_request(
        currentRequestId++,  // to be removed from API?
        vlmExecutionContext->inputRequest.promptText,
        vlmExecutionContext->inputRequest.inputImages,
        vlmExecutionContext->inputRequest.inputVideos,
        vlmExecutionContext->inputRequest.inputAudios,
        vlmExecutionContext->inputRequest.generationConfig);
    return absl::OkStatus();
}

absl::Status VisualLanguageModelServable::validateEndpoint(Endpoint endpoint) const {
    if (endpoint == Endpoint::COMPLETIONS) {
        return absl::InvalidArgumentError("VLM Servable does not support the /completions endpoint. Use /chat/completions or /responses.");
    }
    const auto& audioInputConfig = properties->inputProcessorContext.config.audioInputConfig;
    if (endpoint == Endpoint::TRANSCRIPTIONS && !audioInputConfig.has_value()) {
        return absl::InvalidArgumentError("VLM Servable does not support audio transcriptions");
    }
    return absl::OkStatus();
}

std::shared_ptr<GenAiServableExecutionContext> VisualLanguageModelServable::createExecutionContext() {
    return std::make_shared<VisualLanguageModelServableExecutionContext>();
}

std::shared_ptr<GenAiServableProperties> VisualLanguageModelServable::getProperties() {
    return properties;
}

// Hands the vision route the pipeline applied to the response writer. Every image of the request has to agree on
// it; with mixed routes there is no single value to report and none is written.
static void reportAppliedFineRoute(const std::shared_ptr<VisualLanguageModelServableExecutionContext>& executionContext) {
    if (executionContext->apiHandler->hasAppliedFineRoute()) {
        return;  // a streamed answer comes here once per chunk
    }
    // readable while the answer is still being generated, unlike the performance metrics
    const auto perImage = executionContext->generationHandle->get_image_processor_kwargs();
    std::optional<bool> route;
    for (const ov::AnyMap& applied : perImage) {
        const auto it = applied.find("fine_route");
        if (it == applied.end()) {
            continue;
        }
        const bool fine = it->second.as<bool>();
        if (route.has_value() && route.value() != fine) {
            SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Images of one request took different vision routes; none is reported");
            return;
        }
        route = fine;
    }
    if (route.has_value()) {
        executionContext->apiHandler->setAppliedFineRoute(route.value());
    }
}

absl::Status VisualLanguageModelServable::prepareCompleteResponse(std::shared_ptr<GenAiServableExecutionContext>& executionContext) {
    reportAppliedFineRoute(std::static_pointer_cast<VisualLanguageModelServableExecutionContext>(executionContext));
    auto status = GenAiServable::prepareCompleteResponse(executionContext);
    if (status.ok() && canRecordCompletedRequestMetrics(*executionContext)) {
        recordCompletedRequestMetrics(*executionContext);
    }
    if (status.ok() && llm_calculator_logger->should_log(spdlog::level::debug)) {
        auto vlmExecutionContext = std::static_pointer_cast<VisualLanguageModelServableExecutionContext>(executionContext);
        auto perfMetrics = vlmExecutionContext->generationHandle->get_vlm_perf_metrics();
        logPerfMetrics(perfMetrics);
    }
    return status;
}

absl::Status VisualLanguageModelServable::preparePartialResponse(std::shared_ptr<GenAiServableExecutionContext>& executionContext) {
    // The route is known once the request is in the pipeline; the response writer puts it in the final chunk
    reportAppliedFineRoute(std::static_pointer_cast<VisualLanguageModelServableExecutionContext>(executionContext));
    auto status = GenAiServable::preparePartialResponse(executionContext);
    if (!status.ok()) {
        stopGenerationOnResponseError(std::static_pointer_cast<VisualLanguageModelServableExecutionContext>(executionContext));
        return status;
    }
    if (!executionContext->sendLoopbackSignal && canRecordCompletedRequestMetrics(*executionContext)) {
        recordCompletedRequestMetrics(*executionContext);
    }
    if (status.ok() &&
        !executionContext->sendLoopbackSignal &&
        llm_calculator_logger->should_log(spdlog::level::debug)) {
        auto vlmExecutionContext = std::static_pointer_cast<VisualLanguageModelServableExecutionContext>(executionContext);
        auto perfMetrics = vlmExecutionContext->generationHandle->get_vlm_perf_metrics();
        logPerfMetrics(perfMetrics);
    }
    return status;
}

}  // namespace ovms
