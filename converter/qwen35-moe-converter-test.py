import importlib.util

import torch


spec = importlib.util.spec_from_file_location('qwen35_converter', 'convert-model-qwen35.py')
qwen35 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qwen35)


def test_qwen35_moe_text_plan():
    config = {
        'architectures': ['Qwen3_5MoeForCausalLM'],
        'model_type': 'qwen3_5_moe',
        'hidden_act': 'silu',
        'hidden_size': 8,
        'intermediate_size': 0,
        'num_hidden_layers': 1,
        'num_attention_heads': 2,
        'num_key_value_heads': 2,
        'vocab_size': 16,
        'max_position_embeddings': 128,
        'rope_theta': 10000000,
        'rms_norm_eps': 1e-6,
        'full_attention_interval': 1,
        'num_experts': 256,
        'num_experts_per_tok': 8,
        'moe_intermediate_size': 1024,
        'shared_expert_intermediate_size': 512,
        'head_dim': 4,
        'rope_parameters': {'partial_rotary_factor': 1.0},
    }

    plan = qwen35.Qwen35ModelPlan.__new__(qwen35.Qwen35ModelPlan)
    plan.archType = qwen35.ArchType.QWEN35_MOE
    plan.textConfig = config
    plan.weightsFloatType = 0
    plan.tensors = []
    plan.weightMap = {
        'model.embed_tokens.weight': 'fake.safetensors',
        'model.layers.0.self_attn.q_proj.weight': 'fake.safetensors',
        'model.layers.0.self_attn.k_proj.weight': 'fake.safetensors',
        'model.layers.0.self_attn.v_proj.weight': 'fake.safetensors',
        'model.layers.0.self_attn.o_proj.weight': 'fake.safetensors',
        'model.layers.0.self_attn.q_norm.weight': 'fake.safetensors',
        'model.layers.0.self_attn.k_norm.weight': 'fake.safetensors',
        'model.layers.0.mlp.gate.weight': 'fake.safetensors',
        'model.layers.0.mlp.experts.gate_up_proj': 'fake.safetensors',
        'model.layers.0.mlp.experts.down_proj': 'fake.safetensors',
        'model.layers.0.mlp.shared_expert.gate_proj.weight': 'fake.safetensors',
        'model.layers.0.mlp.shared_expert.up_proj.weight': 'fake.safetensors',
        'model.layers.0.mlp.shared_expert.down_proj.weight': 'fake.safetensors',
        'model.layers.0.mlp.shared_expert_gate.weight': 'fake.safetensors',
        'model.layers.0.input_layernorm.weight': 'fake.safetensors',
        'model.layers.0.post_attention_layernorm.weight': 'fake.safetensors',
        'model.norm.weight': 'fake.safetensors',
        'lm_head.weight': 'fake.safetensors',
        'vision_tower.fake.weight': 'fake.safetensors',
    }

    plan._Qwen35ModelPlan__buildHeader()
    plan._Qwen35ModelPlan__validateLayerTypes()
    plan._Qwen35ModelPlan__buildTensors()

    assert plan.header['n_experts'] == 256
    assert plan.header['n_active_experts'] == 8
    assert plan.header['shared_moe_hidden_dim'] == 512

    routed = [t for t in plan.tensors if t['output_name'] == 'block_matmul_w1']
    routed_w3 = [t for t in plan.tensors if t['output_name'] == 'block_matmul_w3']
    routed_w2 = [t for t in plan.tensors if t['output_name'] == 'block_matmul_w2']
    assert len(routed) == len(routed_w3) == len(routed_w2) == 256
    assert all(t['output_shape'] == (1024, 8) for t in routed)
    assert all(t['output_shape'] == (8, 1024) for t in routed_w2)

    shared = {t['output_name']: t for t in plan.tensors if 'shared' in t['output_name']}
    assert shared['block_matmul_shared_w1']['output_shape'] == (512, 8)
    assert shared['block_matmul_shared_w3']['output_shape'] == (512, 8)
    assert shared['block_matmul_shared_w2']['output_shape'] == (8, 512)
    assert shared['block_moe_shared_gate']['output_shape'] == (1, 8)

    assert not any('vision' in t['source_name'] for t in plan.tensors)


if __name__ == '__main__':
    test_qwen35_moe_text_plan()
    print('Qwen3.5 MoE text converter test passed')
