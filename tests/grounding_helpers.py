"""Explicit scripted audit responses for offline pipeline tests."""
import json


def supported_audit(answer):
    return json.dumps({
        'action': 'answer', 'all_claims_covered': True,
        'claims': [{'text': answer, 'supported': True}],
    })
