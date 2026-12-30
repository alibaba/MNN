# Security Policy

## Supported Versions

Only the latest release branch and `master` receive security fixes:

| Version | Supported |
| ------- | --------- |
| `3.6.x` / `master` | :white_check_mark: |
| `< 3.6` | :x: |

## Threat Model & Trust Boundary

MNN is an in-process C/C++ deep learning inference library designed to execute **trusted models** packaged or deployed by application developers. It is **not** a security sandbox.

- **Model packages, configs, and local paths are trusted artifacts**: Model files (`.mnn`, `.onnx`, `.tflite`, `.pb`, `.gguf`, `.safetensors`, LoRA/adapter weights), external weight files, `config.json`, tokenizer/Jinja `chat_template` files, cache/prompt-cache files, local file paths referenced therein, and inputs to offline tools (`MNNConvert`, `quantized.out`, `llmexport`, `MNNDump2Json`, etc.) are treated as trusted inputs equivalent to executable code.
- **Caller / API contract responsibility**: Applications embedding MNN are responsible for validating untrusted input shapes, types, sizes, and control/index tensors (such as `Gather`, `Scatter`, `Slice`, `StridedSlice`, or `Reshape` parameter inputs) before invoking low-level C++ or Python inference APIs.
- **Primary trust boundary**: High-severity vulnerabilities in supported production runtime components reachable through normal, schema-valid **user data** (e.g., standard image/text/audio payloads) on a real-world trusted model, or in network-exposed components explicitly documented for untrusted remote access.

## Scope

### In Scope (High-Severity Security Issues Only)

We treat the following as security vulnerabilities eligible for private triage:

- **High-severity / critical vulnerabilities** that cross a real trust boundary in supported production runtime components — for example, demonstrable arbitrary code execution, privilege escalation, or cross-boundary memory corruption triggered by normal user data on a valid, real-world trusted model, or critical vulnerabilities in network-exposed service components explicitly intended for untrusted network traffic.

### Out of Scope (Not Security Vulnerabilities / Not Eligible for CVE)

The following are **not** considered security vulnerabilities and **do not qualify for CVE assignment**:

- **Simple memory leaks**, excessive memory consumption, OOM, assertion failures, null pointer dereferences, divide-by-zero, or denial-of-service crashes.
- **Defects triggered by crafted or malformed model packages or configs** (`.mnn`, `.onnx`, `.tflite`, `.pb`, `config.json`, external weights, tokenizer/Jinja templates, cache files, or local file paths referenced in them) during loading, shape inference, graph optimization, or offline conversion/quantization. While we welcome robustness improvements, these are handled as **regular stability/hardening bugs**, not security vulnerabilities.
- **API contract violations & synthetic control-tensor edge cases**: Out-of-range indices, extreme shapes/parameters (e.g., `INT_MIN` / oversized dimensions), or invalid tensor inputs passed into low-level APIs or contrived synthetic graphs without caller-side validation.
- **LLM content & local-only tools**: Prompt injection, model hallucinations/output safety, local CLI demos/benchmarks (`llm_demo`, `llm_bench`, `MNNConvert`, `quantized.out`), and development servers bound to `localhost`.
- Issues that only manifest under sanitizers (ASan/UBSan/MSan), debug builds, or non-default/experimental build options without a demonstrable real-world security impact.
- Issues in demo/example binaries, benchmark tools, test suites, or third-party dependencies.

> For out-of-scope reliability bugs, memory leaks, or model-loading hardening improvements, please open a **regular public GitHub Issue or Pull Request** instead of sending a private security report.

## Submission Requirements (No Automated AI-Scanned Reports)

To maintain report quality and avoid overwhelming maintainers:

- **No automated AI-scanned reports**: Bulk submissions, automated LLM/AI vulnerability scanner outputs, and unverified raw fuzzer dumps are **strictly prohibited**.
- **Mandatory human review**: Every security report **must be manually reviewed, reproduced, and verified by a human researcher** prior to submission.
- **One verified issue per report**: Do not bundle multiple unrelated findings or raw bug lists (e.g., multi-issue `findings.txt` dumps or batch archives) into a single submission.
- **No response guarantee for policy violations**: Maintainers reserve the right to close or ignore automated, bulk, or out-of-scope submissions without triage or response.

Please email qualifying high-severity security reports to **zhaode.wzd@alibaba-inc.com** with:

1. **Affected component & version/commit** (verified on `master` or the latest release).
2. **Minimal, manually verified reproduction** and concise root-cause analysis for a single issue.
3. **Concrete real-world attack scenario** explaining how an attacker crosses MNN's trust boundary and achieves high-severity impact (a sanitizer crash log on a crafted model file or contrived input tensor alone is insufficient).
4. **Human verification statement** confirming the finding was manually audited by a human researcher rather than auto-generated by an AI tool.

**DO NOT open a public GitHub issue for qualifying high-severity security vulnerabilities.**

## CVE, Bounty, and Disclosure Policy

- **CVE Policy & CNA Authority**: MNN maintainers retain final authority to determine whether an issue violates this Threat Model and qualifies as a security vulnerability. Out-of-scope or low-risk bugs will **not** be assigned CVEs. Please do **not** request CVEs from third-party CNAs without prior confirmation from MNN maintainers; per MITRE CNA rules, MNN will formally dispute third-party CVEs filed for out-of-scope or uncoordinated issues.
- **No Bug Bounty / No Financial Rewards**: MNN is a community-maintained open-source project and does **not** operate a bug bounty program or provide financial rewards, grants, or sponsorships for reports.
- **Best-Effort Triage & Credit**: Qualifying reports are reviewed on a best-effort basis. Valid fixes are shipped in regular releases, and reporters may receive credit in Release Notes upon request.
