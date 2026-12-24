"""sRGB colours for Noël. Each print has a ground, motif, trim and shadow."""
RED = (216, 43, 48)
DESIGNS = [
    row.split() for row in (
        '810e29 fff5de ffc568 510e27', '065648 fff2cc ffa843 123643',
        '153678 d8f8ff f5b846 10214e', '732785 fff3d6 edb365 401555',
        '970f31 fff0df eec45b 581328', '198798 e3fff8 ffe187 035069',
        '263257 f0d1a0 ffc971 152139', 'f98982 fff6e0 861e48 b9405d',
        '206da5 fbfcff 89ede5 07336d', '582241 f6d6bd e8b557 231c3e',
        'f3dcaa 0d635d ba6a1b fff9e4', '017066 eaffee ffd164 023c4e',
        '2240a0 65dbd9 f9dc6f 151659', 'bc437a fff6da f2b664 841944',
        '0a6467 c0e9f0 ffb95f 123b4c', '321d68 fff5e5 ffae41 4f204e',
    )
]


def linear(rgb):
    return tuple(((x / 255 + .055) / 1.055)**2.4 if x > 10 else x/3294.6 for x in rgb)


PLASTIC = linear(RED)


# Each ID refers to a pre-baked map. Keep these out of the random print pool.
THREAD_COLORS = {
    16: (20, 122, 57),    # emerald
    17: (24, 58, 158),    # blue
    18: (241, 238, 222),  # pearl
    19: (249, 168, 22),   # yellow
    20: (239, 126, 185),  # pink
}
