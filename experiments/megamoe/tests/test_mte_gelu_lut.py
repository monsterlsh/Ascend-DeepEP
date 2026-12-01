"""Host regression for the MTE lookup table across window plans and launch tilings."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_mte_gelu_lut_window_lifetime(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("C++17 compiler required")
    csrc = Path(__file__).resolve().parents[1] / "csrc"
    # Host-side workspace layout only needs these two CANN integer math helpers.
    math_header = tmp_path / "op_common/op_host/util/math_util.h"
    math_header.parent.mkdir(parents=True)
    math_header.write_text("""
namespace Ops::Base {
template <class A, class B> constexpr auto CeilDiv(A n, B d) { return (n + d - 1) / d; }
template <class A, class B> constexpr auto CeilAlign(A n, B d) { return CeilDiv(n, d) * d; }
}
""")
    tiling_header = tmp_path / "kernel_tiling/kernel_tiling.h"
    tiling_header.parent.mkdir()
    tiling_header.touch()
    source = tmp_path / "lut.cpp"
    source.write_text(r"""
#include <cassert>
#include <cstring>
#include "gelu_lut_setup.hpp"
#include "kernels/mega_moe_common/common/mega_moe_workspace.hpp"
#include "kernels/mega_moe_common/mc2_common/mc2_moe_context.hpp"

int main() {
    using namespace MegaMoeImpl;
    using namespace deepep::megamoe;
    MegaMoeTilingData t{};
    t.bs = t.numMaxTokensPerRank = 512;
    t.epWorldSize = 16;
    t.h = 8192;
    t.moeExpertPerRank = 50;
    t.topK = 25;
    t.aicNum = 28;
    t.blockAivNum = 56;
    t.hiddenDim = 1536;
    t.maxOutputSize = 6400;
    t.mGroupsPerWave = 1;
    t.groupedMatmulMode = GROUPED_MATMUL_MODE_A8W4;
    t.combineQuantMode = COMBINE_NO_QUANT;
    t.topkWeightsPrefetch = 1;
    t.actMode = static_cast<uint8_t>(MegaMoeActMode::GELU);
    const auto table = PackGeluLookupTable(std::vector<uint32_t>(MTE_GELU_LUT_KEY_COUNT, 1234));
    assert(!table.empty());
    const auto words = static_cast<uint16_t>(table.size());
    std::vector<uint8_t> context(Mc2Aclnn::MteContextBytes(words));
    assert(Mc2Aclnn::MTE_GELU_LUT_OFFSET % 32 == 0);
    assert(context.size() == Mc2Aclnn::MTE_GELU_LUT_OFFSET + table.size() * sizeof(uint32_t));
    auto lut = context.data() + Mc2Aclnn::MTE_GELU_LUT_OFFSET;
    std::memcpy(lut, table.data(), words * sizeof(uint32_t));

    auto tail = t;
    tail.bs = 112;
    const auto bytes = std::max(WorkspaceInfo(nullptr, &t).workspaceSize, WorkspaceInfo(nullptr, &tail).workspaceSize);
    std::vector<uint8_t> shared(bytes);
    for (uint32_t bs : {512U, 112U, 512U}) {
        t.bs = bs;
        bool fits = MteGeluLutFits(t, 256U << 10);
        assert(fits == (bs == 512U));
        t.geluLutWords = MteGeluWordsForLaunch(words, fits, false);
        assert(t.geluLutWords == (fits ? words : 0));
        WorkspaceInfo workspace(shared.data(), &t);
        assert(workspace.dispatchRevDataPtr == shared.data());
        std::fill_n(workspace.dispatchRevDataPtr, words * sizeof(uint32_t), 0xa5);
        assert(std::memcmp(lut, table.data(), words * sizeof(uint32_t)) == 0);
    }
    assert(ParseMteGeluImpl(nullptr) == MteGeluImpl::Auto);
    assert(ParseMteGeluImpl("erf") == MteGeluImpl::Erf);
    assert(ParseMteGeluImpl("lut") == MteGeluImpl::Lut);
    assert(MteGeluWordsForLaunch(0, true, false) == 0);
    assert(MteGeluWordsForLaunch(words, true, true) == words);
    try { MteGeluWordsForLaunch(words, false, true); return 1; } catch (const std::invalid_argument&) {}
    try { MteGeluWordsForLaunch(0, true, true); return 1; } catch (const std::invalid_argument&) {}
}
""")
    binary = tmp_path / "lut.exe"
    subprocess.run([compiler, "-std=c++17", "-I", str(csrc), "-I", str(tmp_path),
                    str(source), "-o", str(binary)], check=True)
    subprocess.run([binary], check=True)
