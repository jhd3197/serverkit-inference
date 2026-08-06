"""Inference API endpoints (serverkit-inference).

Mounted at ``/api/v1/inference`` via the manifest's ``entry_point`` +
``url_prefix``. Thin routing over :mod:`hardware`, :mod:`catalog`,
:mod:`advisor` and :mod:`planner` -- all the logic is in those, so it stays
testable without a Flask app.

Everything here is read-only. Deploying a model goes through ServerKit's
normal template -> DeploymentJob path so it rides the Deploy Console like any
other install; this blueprint's job is to answer "what should I deploy, and
will it work" before that happens.
"""
from flask import Blueprint, jsonify, request
from flask_jwt_extended import jwt_required

from . import advisor, catalog, hardware, planner

inference_bp = Blueprint('inference', __name__)


def _int_arg(name: str, default=None):
    raw = request.args.get(name)
    if raw in (None, ''):
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


@inference_bp.route('/profile', methods=['GET'])
@jwt_required()
def profile():
    """What this host can actually run: CPU, RAM, disk, GPUs, and whether
    Docker can reach the GPUs at all."""
    return jsonify(hardware.probe(force=request.args.get('refresh') == '1'))


@inference_bp.route('/catalog', methods=['GET'])
@jwt_required()
def catalog_listing():
    """Every model, scored against this host.

    Rows that cannot run are still returned, with an explanation -- detected
    hardware advises, it never hides a feature.
    """
    host = hardware.probe()
    return jsonify({
        'profile': host,
        'models': planner.catalog_for_host(
            host,
            context=_int_arg('context'),
            concurrency=_int_arg('concurrency', 1) or 1,
        ),
    })


@inference_bp.route('/catalog/<model_id>', methods=['GET'])
@jwt_required()
def model_detail(model_id):
    model = catalog.get(model_id)
    if model is None:
        return jsonify({'error': f"Unknown model '{model_id}'"}), 404

    host = hardware.probe()
    context = _int_arg('context')
    concurrency = _int_arg('concurrency', 1) or 1

    quants = []
    for quant in model.get('quants', []):
        assessment = advisor.assess(model, quant['id'], host,
                                    context=context, concurrency=concurrency)
        quants.append({
            'quant': quant,
            'assessment': assessment,
            'recommended_engine': planner.recommend_engine(model, quant['id'], host),
        })

    return jsonify({'model': model, 'profile': host, 'quants': quants})


@inference_bp.route('/plan', methods=['POST'])
@jwt_required()
def deployment_plan():
    """Verdict + engine + template + blockers for one model/quant."""
    body = request.get_json(silent=True) or {}
    model_id = body.get('model_id')
    quant_id = body.get('quant_id')
    if not model_id or not quant_id:
        return jsonify({'error': 'model_id and quant_id are required'}), 400

    try:
        result = planner.plan(
            model_id, quant_id, hardware.probe(),
            context=body.get('context'),
            concurrency=int(body.get('concurrency') or 1),
        )
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 404
    return jsonify(result)


@inference_bp.route('/preflight/gpu', methods=['POST'])
@jwt_required()
def gpu_preflight():
    """Prove GPU passthrough by actually running a container with --gpus all.

    The cheap probes can both look healthy on a host where passthrough is
    still broken (mismatched driver/toolkit versions, a runtime registered but
    misconfigured). This is the only check that settles it, and it pulls an
    image, so it is an explicit action rather than part of every page load.
    """
    hardware.invalidate()
    host = hardware.probe(force=True)
    result = hardware.gpu_passthrough_smoke_test() if host['gpus'] else {
        'ok': False, 'gpus_visible': [],
        'error': 'no NVIDIA GPU detected on this host',
    }
    return jsonify({'profile': host, 'smoke_test': result})
