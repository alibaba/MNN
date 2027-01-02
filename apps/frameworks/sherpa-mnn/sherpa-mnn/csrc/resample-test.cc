// sherpa-mnn/csrc/resample-test.cc
//
// Copyright (c) 2027 offlineartisan
// SPDX-License-Identifier: Apache-2.0

#include "sherpa-mnn/csrc/resample.h"

#include <algorithm>
#include <vector>

#include "gtest/gtest.h"

namespace sherpa_mnn {

TEST(LinearResample, IrregularChunksMatchOneShot) {
  // A single phase (integer decimation), 160 phases and upsampling.
  for (int rate : {48000, 44100, 8000}) {
    const float cutoff = 0.495 * std::min(rate, 16000);
    LinearResample resampler(rate, 16000, cutoff, 6);
    std::vector<float> input(1597);
    for (size_t i = 0; i < input.size(); ++i) {
      input[i] = (static_cast<int>((i * 31) % 89) - 44) / 64.0f;
    }

    std::vector<float> whole, chunk, streamed;
    resampler.Resample(input.data(), input.size(), true, &whole);
    ASSERT_EQ(whole.size(), (input.size() * 16000 + rate - 1) / rate);

    // Resume mid-unit, cross a wrap and flush the tail without new input.
    size_t offset = 0;
    for (int size : {1, 7, 119, 2, 441, 1027}) {
      resampler.Resample(input.data() + offset, size, false, &chunk);
      streamed.insert(streamed.end(), chunk.begin(), chunk.end());
      offset += size;
    }
    resampler.Resample(nullptr, 0, true, &chunk);
    streamed.insert(streamed.end(), chunk.begin(), chunk.end());
    ASSERT_EQ(streamed.size(), whole.size());
    for (size_t i = 0; i < whole.size(); ++i) {
      // Targets with FMA may contract edge and interior taps differently.
      EXPECT_NEAR(streamed[i], whole[i], 1e-6f) << rate << " Hz, sample " << i;
    }
  }
}

}  // namespace sherpa_mnn
