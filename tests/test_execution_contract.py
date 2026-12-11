from types import SimpleNamespace

import pytest

from llm_benchmark_runner.cli import parser, resolve
from llm_benchmark_runner.errors import BenchmarkError
from llm_benchmark_runner.execution_contract import validate_execution_contract, validate_fixture_append
from llm_benchmark_runner.runner import Runner
from llm_benchmark_runner.workload.coding import CodingFactory
from test_cli import write_tokenizer
from test_coding import inputs


def arguments(tokenizer):
    return ['run', '--base-url', 'http://127.0.0.1:1', '--model', 'fixture-model',
            '--tokenizer', str(tokenizer), '--adapter', 'llama-cpp', '--out', '/unused']


def test_plain_cli_defaults_are_the_standard_2k_256_curve(tmp_path):
    tokenizer = tmp_path/'tokenizer.json'
    write_tokenizer(tokenizer)
    settings, _, _ = resolve(parser().parse_args(arguments(tokenizer)))
    assert settings['workload'] == 'standard'
    assert settings['followup_tokens'] == 2048 and settings['output_tokens'] == 256
    assert settings['depths'] == list(range(0, 65537, 8192))
    assert settings['concurrency'] == [1] and settings['repeats'] == 2


def test_fixed_python_defaults_ignore_model_serving_budget(tmp_path):
    tokenizer, _, profile, _ = inputs(tmp_path)
    from llm_benchmark_runner.storage import read_json, write_json
    value = read_json(profile); value['max_output_tokens'] = 262144; write_json(profile, value)
    args = arguments(tokenizer)+['--workload', 'coding-append-2k-v2', '--renderer-profile', str(profile)]
    settings, _, _ = resolve(parser().parse_args(args))
    assert settings['output_tokens'] == 256 and settings['followup_tokens'] == 2048
    assert settings['cases'] == ['patch'] and settings['generation_policy'] == 'fixed-output'
    changed, _, _ = resolve(parser().parse_args(args+['--max-output-tokens', '512']))
    assert changed['output_tokens'] == 512


def test_retired_path_is_rejected_by_cli_and_fixture_constructor():
    with pytest.raises(SystemExit):
        parser().parse_args(arguments('unused')+['--workload', 'coding-turn-v2'])
    with pytest.raises(BenchmarkError, match='retired'):
        CodingFactory(None, {'workload': 'coding-turn-v2'}, 0, 0)


def test_direct_execution_cannot_bypass_retired_guard():
    with pytest.raises(BenchmarkError, match='retired'):
        Runner(settings={'workload': 'coding-turn-v2'}, endpoint='http://127.0.0.1:1',
               api_key_env=None, timeout=1, tokenizer=None, progress=lambda _: None)


def test_natural_output_saved_jobs_cannot_silently_resume():
    with pytest.raises(BenchmarkError, match='new fixed-output'):
        validate_execution_contract({'workload': 'coding-append-2k-v2', 'followup_tokens': 2048, 'output_tokens': 262144})


def test_tiny_fixture_is_rejected_independently_of_full_context_length():
    tiny = SimpleNamespace(depth=65536, measured=SimpleNamespace(expected_server_tokens=65536+88))
    with pytest.raises(BenchmarkError, match='2048'):
        validate_fixture_append(tiny)
    exact = SimpleNamespace(depth=65536, measured=SimpleNamespace(expected_server_tokens=65536+2048))
    validate_fixture_append(exact)


def test_explicit_8k_contract_keeps_default_2k_guard(tmp_path):
    tokenizer, _, profile, _ = inputs(tmp_path)
    args = arguments(tokenizer)+['--workload', 'coding-append-8k-v2', '--renderer-profile', str(profile)]
    settings, _, _ = resolve(parser().parse_args(args))
    assert settings['followup_tokens'] == 8192 and settings['output_tokens'] == 256
    validate_execution_contract(settings)
    for wrong in (88, 2048):
        with pytest.raises(BenchmarkError, match='8192'):
            validate_execution_contract({**settings, 'followup_tokens': wrong})
    fixture = SimpleNamespace(depth=65536, measured=SimpleNamespace(expected_server_tokens=65536+8192))
    validate_fixture_append(fixture, 8192)
    with pytest.raises(BenchmarkError, match='2048'):
        validate_fixture_append(fixture)


def test_independent_report_rejects_contradictory_8k_settings(tmp_path):
    from llm_benchmark_runner.coding_report import report_coding
    with pytest.raises(BenchmarkError, match='8192'):
        report_coding(tmp_path, {'protocol':'model-rendered-coding-v2','workload':'coding-append-8k-v2',
                     'followup_tokens':2048,'generation_policy':'fixed-output','output_tokens':256})
