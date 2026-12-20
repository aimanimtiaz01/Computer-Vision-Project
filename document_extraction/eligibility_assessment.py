"""Pure, testable AMIS admission eligibility rules (demo policy)."""
from decimal import Decimal, InvalidOperation

MATRIC_MIN = Decimal('10')
INTERMEDIATE_MIN = Decimal('30')
FIRST_YEAR_MIN = Decimal('60')
CBT_PASS_MIN = Decimal('60')
ALLOW_PROVISIONAL_CBT = True  # Change to False if university disallows it


def percentage(obtained, total):
    try:
        o, t = Decimal(str(obtained)), Decimal(str(total))
    except (InvalidOperation, TypeError, ValueError):
        raise ValueError('Obtained and total marks must be numeric.')
    if not o.is_finite() or not t.is_finite() or t <= 0 or o < 0 or o > t:
        raise ValueError('Marks must satisfy 0 <= obtained <= total, total > 0.')
    return float((o / t * 100).quantize(Decimal('0.01')))


def assessment(records):
    """records maps matric/intermediate_complete/first_year to confirmed dicts.
    Never decide on unconfirmed or missing records. Values are in percentages.
    """
    result = {
        'academic_eligibility_status': 'Information Incomplete – Review or Re-upload Required',
        'cbt_eligibility_status': 'Blocked',
        'result_awaiting_status': False,
        'matric_percentage': None, 'intermediate_percentage': None,
        'first_year_percentage': None,
        'assessment_remarks': 'Confirm readable Matric and Intermediate documents.',
        'cbt_result': 'Not Taken', 'final_admission_decision': 'Pending'
    }
    for kind, field in [('matric', 'matric_percentage'),
                        ('intermediate_complete', 'intermediate_percentage'),
                        ('first_year', 'first_year_percentage')]:
        r = records.get(kind)
        if r and r.get('confirmed'):
            try:
                result[field] = percentage(r.get('obtained_marks'), r.get('total_marks'))
            except ValueError:
                result['assessment_remarks'] = f'Invalid or incomplete marks for {kind}.'
                return result
    matric = result['matric_percentage']
    complete = result['intermediate_percentage']
    first = result['first_year_percentage']
    if matric is None:
        result['assessment_remarks'] = 'Confirmed Matric marksheet required.'
        return result
    if complete is not None:
        if Decimal(str(matric)) >= MATRIC_MIN and Decimal(str(complete)) >= INTERMEDIATE_MIN:
            result.update(academic_eligibility_status='Eligible',
                          cbt_eligibility_status='Allowed',
                          assessment_remarks='Matric and completed Intermediate criteria satisfied.')
        else:
            result.update(academic_eligibility_status='Not Eligible',
                          assessment_remarks='Matric or completed Intermediate is below the threshold.')
        return result
    if first is not None:
        result['result_awaiting_status'] = True
        if Decimal(str(matric)) >= MATRIC_MIN and Decimal(str(first)) >= FIRST_YEAR_MIN:
            result.update(academic_eligibility_status='Provisionally Eligible – Intermediate Result Awaiting',
                          cbt_eligibility_status='Allowed' if ALLOW_PROVISIONAL_CBT else 'Blocked',
                          assessment_remarks='Final Intermediate marksheet required later; reassessment mandatory.')
        else:
            result.update(academic_eligibility_status='Not Eligible',
                          assessment_remarks='Matric or first-year result is below the threshold.')
        return result
    result['assessment_remarks'] = 'Confirmed completed Intermediate or first-year marksheet required.'
    return result


def cbt_result(score, total=100):
    p = percentage(score, total)
    return {'percentage': p, 'status': 'Passed' if Decimal(str(p)) >= CBT_PASS_MIN else 'Failed'}
