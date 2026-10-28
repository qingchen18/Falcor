"""CPU-only command identities and auxiliary diagnostic contracts.

Capacity overflow means conservative private-list fallback, not lost deposits.
Reservation counters can exceed capacity; only successfully allocated bins are
bounded by it. Internal stage times describe the last execution, never P50.
"""
import math


MAX_BINS = 1048576


def command_value(command, flag, converter=str, default=None):
    if flag not in command:
        return default
    index = command.index(flag)
    if index + 1 >= len(command):
        raise ValueError('Missing value after ' + flag)
    return converter(command[index + 1])


def variant_from_command(command):
    renderer = command_value(command, '--renderer')
    if renderer != 'sspm-v6':
        return {'renderer': renderer, 'cameraPolicy': 'original', 'implementation': 'original'}
    return {'renderer': renderer,
            'cameraPolicy': 'legacy-fixed-lobe' if '--legacy-camera-sampling' in command else 'native-importance',
            'photonTraversal': 'reference-anyhit' if '--reference-photon-traversal' in command else 'opaque-fast',
            'bandwidth': 'same-sample' if '--v6-coupled-bandwidth' in command else 'two-fold-crossfit',
            'coverageEnabled': '--v6-disable-coverage' not in command,
            'auxiliaryCellAggregation': '--v6-aux-cell-bins' in command,
            'activeBinCapacity': command_value(command, '--v6-aux-bin-capacity', int, MAX_BINS)}


def variant_label(variant):
    if variant.get('renderer') != 'sspm-v6':
        return str(variant.get('renderer')) + '-original'
    return '/'.join((variant['cameraPolicy'], variant['photonTraversal'], variant['bandwidth'],
                     'coverage' if variant['coverageEnabled'] else 'no-coverage',
                     'cell-bins-' + str(variant['activeBinCapacity']) if variant['auxiliaryCellAggregation'] else 'private'))


def auxiliary_diagnostics(receiver, enabled, capacity):
    """Validate new counters without treating conservative fallback as failure."""
    diagnostics = receiver.get('cellAggregation')
    if not isinstance(diagnostics, dict):
        return {'passed': False, 'error': 'Missing cellAggregation diagnostics'}
    names = ('physicalDeposits', 'allPassEvents', 'mixedEvents', 'uniqueBins', 'fallbackCells',
             'fallbackPhotonEvents', 'binReservations', 'binOverflow', 'allFailEvents')
    checks = {'enabledMatchesSetting': diagnostics.get('enabled') is enabled,
              'versionSupported': type(diagnostics.get('version')) is int and diagnostics['version'] == 1,
              'membershipPolicyRecorded': isinstance(diagnostics.get('membership'), str) and bool(diagnostics['membership']),
              'integerNonnegativeCounters': all(isinstance(diagnostics.get(key), int) and
                  not isinstance(diagnostics.get(key), bool) and diagnostics[key] >= 0 for key in names)}
    if checks['integerNonnegativeCounters']:
        checks['successfulBinsWithinCapacity'] = diagnostics['uniqueBins'] <= capacity
        logical = receiver.get('auxDeposits')
        checks['physicalNoGreaterThanLogical'] = isinstance(logical, int) and 0 <= diagnostics['physicalDeposits'] <= logical
        if not enabled:
            checks['privatePhysicalEqualsLogical'] = diagnostics['physicalDeposits'] == logical
            checks['privateHasNoBinEvents'] = all(diagnostics[key] == 0 for key in names if key != 'physicalDeposits')
    return {'passed': all(checks.values()), 'checks': checks, 'reported': diagnostics,
            'scope': 'Last generated frame counters. binOverflow/fallbackCells are permitted conservative fallback; binReservations need not fit capacity.'}


def close_float(first, second):
    return (isinstance(first, (int, float)) and not isinstance(first, bool) and math.isfinite(first) and
            math.isclose(first, second, rel_tol=1e-6, abs_tol=1e-7))
