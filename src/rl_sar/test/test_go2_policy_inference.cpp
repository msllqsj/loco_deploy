/*
 * Copyright (c) 2024-2025 Ziqi Fan
 * SPDX-License-Identifier: Apache-2.0
 */

#include "inference_runtime.hpp"
#include "observation_buffer.hpp"
#include <yaml-cpp/yaml.h>
#include <cmath>
#include <stdexcept>

void require(bool condition, const std::string& message)
{
    if (!condition) throw std::runtime_error(message);
}

void test_policy(const std::string& config_name, bool uses_history_input)
{
    const std::string directory = std::string(POLICY_DIR) + "/go2/" + config_name + "/";
    const auto config = YAML::LoadFile(directory + "config.yaml")["go2/" + config_name];
    const auto model_path = directory + config["model_name"].as<std::string>();
    auto model = InferenceRuntime::ModelFactory::load_model(model_path);
    require(model && model->is_loaded(), config_name + ": model load failed");
    require(model->uses_policy_history_input() == uses_history_input,
            config_name + ": incorrect input signature detection");

    const int num_obs = config["num_observations"].as<int>();
    const auto history_ids = config["observations_history"].as<std::vector<int>>();
    const int history_length = *std::max_element(history_ids.begin(), history_ids.end()) + 1;
    ObservationBuffer buffer(1, {3, 3, 3, 12, 12, 12}, history_length,
                             config["observations_history_priority"].as<std::string>());
    std::vector<float> observation(num_obs);
    // Distinct frames and terms expose reversed history or swapped model inputs.
    for (int step = 0; step < history_length; ++step)
    {
        for (int i = 0; i < num_obs; ++i) observation[i] = step * 0.1f + i * 0.001f;
        buffer.insert(observation);
    }
    const auto history = buffer.get_obs_vec(history_ids);
    require(history.size() == num_obs * history_ids.size(), "Incorrect history size");
    for (size_t frame = 0; frame < history_ids.size(); ++frame)
    {
        for (int i = 0; i < num_obs; ++i)
        {
            const float expected = (history_length - 1 - history_ids[frame]) * 0.1f + i * 0.001f;
            require(std::abs(history[frame * num_obs + i] - expected) < 1e-6f,
                    "Incorrect history order");
        }
    }

    const std::vector<std::vector<float>> inputs = uses_history_input
        ? std::vector<std::vector<float>>{observation, history}
        : std::vector<std::vector<float>>{history};
    const auto output = model->forward(inputs);
    require(output.size() == config["num_of_dofs"].as<size_t>(), "Incorrect action count");

    auto direct = torch::jit::load(model_path);
    torch::NoGradGuard no_grad;
    const auto history_tensor = torch::tensor(history).reshape({1, static_cast<int64_t>(history.size())});
    const auto observation_tensor = torch::tensor(observation).reshape({1, num_obs});
    const auto expected = (uses_history_input
        ? direct.forward({observation_tensor, history_tensor})
        : direct.forward({history_tensor})).toTensor().contiguous();
    for (size_t i = 0; i < output.size(); ++i)
    {
        require(std::isfinite(output[i]) && std::abs(output[i] - expected.data_ptr<float>()[i]) < 1e-5f,
                config_name + ": runtime differs from direct TorchScript inference");
    }

    bool rejected_empty_input = false;
    try { model->forward({}); }
    catch (const std::invalid_argument&) { rejected_empty_input = true; }
    require(rejected_empty_input, "Empty input must be rejected");
}

int main()
{
    test_policy("dreamwaq", true);
    test_policy("himloco", false);
    std::cout << "DreamWaQ dual-input and HIMLoco single-input regression checks passed" << std::endl;
}
