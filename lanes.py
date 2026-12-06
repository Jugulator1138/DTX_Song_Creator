"""Drum lanes: DTX channel, General MIDI note, Metal Template sample, mix settings."""

# order = MIDI track order and DTX writing order
LANES = {
    'BD':  dict(name='Kick',          ch='13', gm=36, sample='036_kick_.ogg',            vol=80, pan=0),
    'SD':  dict(name='Snare',         ch='12', gm=38, sample='040_snare_s_.ogg',         vol=80, pan=-10),
    'HH':  dict(name='Hi-hat closed', ch='11', gm=42, sample='HiHat_Custom_Closed.wav',  vol=80, pan=-30),
    'HHO': dict(name='Hi-hat open',   ch='18', gm=46, sample='101_hh_open_.ogg',         vol=70, pan=-30),
    'HT':  dict(name='High tom',      ch='14', gm=48, sample='047_ht_.ogg',              vol=90, pan=0),
    'LT':  dict(name='Low tom',       ch='15', gm=45, sample='045_Low_Tom.ogg',          vol=70, pan=20),
    'FT':  dict(name='Floor tom',     ch='17', gm=43, sample='043_ft_.ogg',              vol=90, pan=40),
    'CY':  dict(name='Crash',         ch='16', gm=49, sample='057_rc_crash_.ogg',        vol=70, pan=10),
    'LC':  dict(name='Left crash',    ch='1A', gm=57, sample='055_lc_crash_.ogg',        vol=70, pan=-30),
    'RD':  dict(name='Ride',          ch='19', gm=51, sample='052_rc_ride_tip_.ogg',     vol=80, pan=50),
}

# velocity tiers -> volume factor (DTX has no per-note velocity; each tier is its own chip)
TIERS = ((96, 1.0), (72, 0.8), (48, 0.6), (0, 0.4))


def tier(velocity: int) -> int:
    for i, (floor, _) in enumerate(TIERS):
        if velocity >= floor:
            return i
    return len(TIERS) - 1
