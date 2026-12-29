//
//  onnxConverter.cpp
//  MNNConverter
//
//  Created by MNN on 2019/01/31.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include <iostream>
#include <queue>
#include <set>

#include "MNN_generated.h"
#include "OnnxUtils.hpp"
#include "logkit.h"

#include "OnnxTmpGraph.hpp"
#include "flatbuffers/idl.h"
#include "flatbuffers/minireflect.h"
#include "flatbuffers/util.h"
#include "onnx.pb.h"
#include "onnxConverter.hpp"
#include "onnxOpConverter.hpp"

// Recurrent outputs are positional: an omitted Y must not become an alias
// of Y_h. Give explicitly empty output slots private, unique tensor names
// before the graph is imported (including recurrent nodes inside subgraphs).
static void nameOmittedRecurrentOutputs(onnx::GraphProto* graph) {
    const std::string prefix = "__mnn_omitted_recurrent_output_";
    std::set<std::string> usedNames;
    std::vector<std::string*> omitted;
    std::vector<onnx::GraphProto*> graphs{graph};
    auto reserve = [&](const std::string& name) {
        if (name.compare(0, prefix.size(), prefix) == 0) {
            usedNames.insert(name);
        }
    };
    while (!graphs.empty()) {
        auto current = graphs.back();
        graphs.pop_back();
        for (const auto& input : current->input()) {
            reserve(input.name());
        }
        for (const auto& output : current->output()) {
            reserve(output.name());
        }
        for (const auto& value : current->value_info()) {
            reserve(value.name());
        }
        for (const auto& initializer : current->initializer()) {
            reserve(initializer.name());
        }
        for (const auto& initializer : current->sparse_initializer()) {
            reserve(initializer.values().name());
        }
        for (auto& node : *current->mutable_node()) {
            reserve(node.name());
            const bool recurrent = (node.domain().empty() || node.domain() == "ai.onnx") &&
                                   (node.op_type() == "GRU" || node.op_type() == "RNN");
            for (const auto& input : node.input()) {
                reserve(input);
            }
            for (auto& output : *node.mutable_output()) {
                if (recurrent && output.empty()) {
                    omitted.push_back(&output);
                } else {
                    reserve(output);
                }
            }
            for (auto& attr : *node.mutable_attribute()) {
                if (attr.has_g()) {
                    graphs.push_back(attr.mutable_g());
                }
                for (auto& subgraph : *attr.mutable_graphs()) {
                    graphs.push_back(&subgraph);
                }
            }
        }
    }
    size_t ordinal = 0;
    for (auto output : omitted) {
        std::string name;
        do {
            name = prefix + std::to_string(ordinal++);
        } while (!usedNames.insert(name).second);
        *output = name;
    }
}

int onnx2MNNNet(const std::string inputModel, const std::string bizCode,
                std::unique_ptr<MNN::NetT>& netT, MNN::OpT* meta, std::vector<std::string>& inputNames,
                bool useGeluApproximation) {
    std::string modelDir;
    size_t pos = inputModel.find_last_of("\\/");
    if (pos != std::string::npos) {
        modelDir = inputModel.substr(0, pos + 1);
    }

    onnx::ModelProto onnxModel;
    // read ONNX Model
    bool success = onnx_read_proto_from_binary(inputModel.c_str(), &onnxModel);
    DCHECK(success) << "read onnx model failed: " << inputModel;
    if (!success) {
        MNN_ERROR("[ERROR] Model file is not onnx model.\n");
        return 1;
    }

    int opsetVersion = 13;
    bool hasDefaultDomain = false;
    for (const auto& opset : onnxModel.opset_import()) {
        if (opset.domain().empty()) {
            opsetVersion = static_cast<int>(opset.version());
            hasDefaultDomain = true;
            break;
        }
    }
    // Prefer the first empty-domain import, falling back to the first ai.onnx alias.
    // Conflicting/repeated standard imports can resolve differently in other runtimes.
    if (!hasDefaultDomain) {
        for (const auto& opset : onnxModel.opset_import()) {
            if (opset.domain() == "ai.onnx") {
                opsetVersion = static_cast<int>(opset.version());
                break;
            }
        }
    }
    LOG(INFO) << "ONNX Model ir version: " << onnxModel.ir_version();
    LOG(INFO) << "ONNX Model opset version: " << opsetVersion;

    nameOmittedRecurrentOutputs(onnxModel.mutable_graph());
    const auto& onnxGraph = onnxModel.graph();
    const int nodeCount   = onnxGraph.node_size();
    if (0 == nodeCount) {
        MNN_ERROR("[ERROR] Invalid ONNX Model:%s\n", inputModel.c_str());
        return 1;
    }
    for (int i=0; i<onnxGraph.input_size(); ++i) {
        inputNames.emplace_back(onnxGraph.input(i).name());
    }
    std::unique_ptr<OnnxScope> scope(new OnnxScope(&onnxGraph, netT.get(), modelDir));
    scope->mOpsetVersion = opsetVersion;
    scope->mUseGeluApproximation = useGeluApproximation;
    // find the inputs which do not have initializer
    const auto& initializers         = scope->mInitializers;
    const auto& inputs               = scope->mInputs;
    const auto& outputs              = scope->mOutputs;
    // set input node to MNN net
    for (const auto& iter : inputs) {
        bool notHaveInitializer = initializers.find(iter.first) == initializers.end();
        if (notHaveInitializer) {
            MNN::OpT* MNNOp  = new MNN::OpT;
            MNNOp->name      = iter.first;
            MNNOp->type      = MNN::OpType_Input;
            MNNOp->main.type = MNN::OpParameter_Input;
            auto inputParam  = new MNN::InputT;
            const auto it    = inputs.find(iter.first);
            //FUNC_PRINT_ALL(iter.first.c_str(), s);
            DCHECK(it != inputs.end()) << "Input Paramter ERROR ==> " << iter.first;
            const auto& tensorInfo = (it->second)->type().tensor_type();
            const int inputDimSize = tensorInfo.shape().dim_size();
            inputParam->dims.resize(inputDimSize);
            for (int i = 0; i < inputDimSize; ++i) {
                const auto& dim = tensorInfo.shape().dim(i);
                if (dim.has_dim_value()) {
                    inputParam->dims[i] = static_cast<int32_t>(dim.dim_value());
                } else {
                    inputParam->dims[i] = -1;
                }
            }
            inputParam->dtype   = onnxOpConverter::convertDataType(tensorInfo.elem_type());
            inputParam->dformat = MNN::MNN_DATA_FORMAT_NCHW;
            MNNOp->outputIndexes.push_back(scope->declareTensor(iter.first));
            MNNOp->main.value = inputParam;
            netT->oplists.emplace_back(MNNOp);
        }
    }

    // onnx model not all topo sort graph, sort it
    std::vector<int> idxMap = OnnxScope::topoSort(onnxGraph);

    auto makeConst = [&](const std::string& inputName) {
        const auto it         = initializers.find(inputName);
        if (it != initializers.end() && scope->lookupTensor(it->first) == -1) {
            // Create const Op
            MNN::OpT* constOp   = new MNN::OpT;
            constOp->type       = MNN::OpType_Const;
            constOp->main.type  = MNN::OpParameter_Blob;
            constOp->main.value = onnxOpConverter::convertTensorToBlob(it->second, modelDir, constOp);
            constOp->name    = it->first;
            constOp->outputIndexes.push_back(scope->declareTensor(it->first));
            netT->oplists.emplace_back(constOp);
            scope->insertConstant(inputName, constOp);
        }
    };
    for (int i=0; i<onnxGraph.output_size(); ++i) {
        makeConst(onnxGraph.output(i).name());
    }
    // Declare all outputs
    for (int idx = 0; idx < nodeCount; ++idx) {
        int i = idxMap.size() == nodeCount ? idxMap[idx] : idx;
        const auto& onnxNode = onnxGraph.node(i);
        for (int k = 0; k < onnxNode.output_size(); k++) {
            scope->declareTensor(onnxNode.output(k));
        }
    }

    // onnx node ==> MNN node
    for (int idx = 0; idx < nodeCount; ++idx) {
        int i = idxMap.size() == nodeCount ? idxMap[idx] : idx;
        const auto& onnxNode = onnxGraph.node(i);
        const auto& opType   = onnxNode.op_type();

        // name maybe null, use the first output name as node-name
        const auto& name = onnxNode.output(0);
        auto opConverter = onnxOpConverterSuit::get()->search(opType);

        MNN::OpT* MNNOp  = new MNN::OpT;
        MNNOp->name      = name;
        MNNOp->type      = opConverter->opType();
        MNNOp->main.type = opConverter->type();

        // convert initializer to be Constant node(op)
        for (int k = 0; k < onnxNode.input_size(); ++k) {
            const auto& inputName = onnxNode.input(k);
            makeConst(inputName);
        }

        // build input and output
        for (int k = 0; k < onnxNode.input_size(); k++) {
            int inputIdx = scope->lookupTensor(onnxNode.input(k));
            if (inputIdx < 0) {
                LOG(INFO) << "Check it out ==> " << MNNOp->name << " has empty input, the index is " << k;
            }
            MNNOp->inputIndexes.push_back(inputIdx);
        }
        for (int k = onnxNode.input_size() - 1; k >= 0 && MNNOp->inputIndexes[k] < 0; --k) {
            MNNOp->inputIndexes.pop_back();
        }
        for (int k = 0; k < onnxNode.output_size(); k++) {
            MNNOp->outputIndexes.push_back(scope->declareTensor(onnxNode.output(k)));
        }
        // build op
        opConverter->run(MNNOp, &onnxNode, scope.get());
        if (MNNOp->type == MNN::OpType_Const) {
            scope->insertConstant(name, MNNOp);
        }
        netT->oplists.emplace_back(MNNOp);
    }
    netT->tensorNumber = netT->tensorName.size();
    // set MNN net output name
    for (int i = 0; i < onnxGraph.output_size(); ++i) {
        const auto& output = onnxGraph.output(i);
        netT->outputName.emplace_back(output.name());
    }

    netT->sourceType = MNN::NetSource_ONNX;
    netT->bizCode    = bizCode;
    auto metaSize = onnxModel.metadata_props_size();
    for (int i=0; i<metaSize; ++i) {
        std::unique_ptr<MNN::AttributeT> dstMeta(new MNN::AttributeT);
        auto srcMeta = onnxModel.metadata_props(i);
        dstMeta->key = srcMeta.key();
        dstMeta->s = srcMeta.value();
        meta->main.AsExtra()->attr.emplace_back(std::move(dstMeta));
    }

    return 0;
}
