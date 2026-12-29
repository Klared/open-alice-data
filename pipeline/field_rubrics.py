"""Labelling rubric and sampling vocabulary of every field.

A rubric's text is part of the key of every label stored with it (label_store.labeller_key): do not edit it.
TARGET_LEXICONS only steers which papers rescue_sample.py draws for labelling; it never decides what is admitted.
"""

import re

import rescue_rubric

NEW_FIELDS = ("photonics", "nanofabrication")
FIELDS = ("quantum", *NEW_FIELDS)

QUESTIONS = {
    "quantum": rescue_rubric.QUESTION,
    "photonics": {
        "type": "score",
        "instructions": (
            "Decide from the title and abstract alone whether this paper is photonics research. "
            "Light means ultraviolet, visible or infrared radiation, and terahertz waves made or handled by optical means. "
            "CORE: the central subject is generating, guiding, manipulating or detecting light, or the devices and "
            "materials made for it (lasers, LEDs and other light sources, integrated photonics, optical fibres and "
            "waveguides, photonic crystals, plasmonics, optical metasurfaces and metamaterials, nonlinear and ultrafast "
            "optics, modulators, photodetectors, optical communication hardware, light-matter interaction). "
            "PERIPHERAL: light is a tool or a side aspect of a study about something else (spectroscopy, microscopy or "
            "laser processing used to study or make a material, sample or patient; solar cells; routine optical "
            "characterisation; optical network protocols and traffic; medical laser treatment). "
            "NOT: light and optics are incidental, metaphorical or absent, as in radio, microwave or terahertz wireless "
            "links, antennas and superconducting microwave circuits without an optical part."
        ),
        "criteria": {
            "CORE": "central subject is generating, guiding, manipulating or detecting light",
            "PERIPHERAL": "light only as a tool or side aspect of another subject",
            "NOT": "not photonics research",
        },
    },
    "nanofabrication": {
        "type": "score",
        "instructions": (
            "Decide from the title and abstract alone whether this paper is nanofabrication research. "
            "CORE: the central subject is how nano- or microstructures are made, that is the process itself, its "
            "mechanism, control or capability (lithography and patterning, nanoimprint, etching, focused-ion-beam "
            "milling, atomic-layer or thin-film deposition, epitaxial or nanowire growth, block-copolymer or directed "
            "self-assembly, wafer bonding, process integration). "
            "PERIPHERAL: a structure, device or material is studied for its properties or use and its fabrication is "
            "only a step that is reported (transistors, sensors, MEMS, microfluidic chips, photonic devices, film "
            "characterisation), or something is made by other means (nanoparticle synthesis in solution, "
            "wear-resistant coatings, conventional machining, 3D printing of large parts). "
            "NOT: making nano- or microstructures is incidental or absent."
        ),
        "criteria": {
            "CORE": "central subject is the process of making nano- or microstructures",
            "PERIPHERAL": "fabrication is only a reported step, or not nano- or microfabrication",
            "NOT": "not nanofabrication research",
        },
    },
}

TARGET_LEXICONS = {
    # physics terms near quantum; the rule-based filter already looked for the word itself
    "quantum": re.compile(
        r"josephson|superconduct|superfluid|bose[- ]einstein|condensat|squeez|single[- ]photon|"
        r"photon(?:ic)? (?:pair|entangl|correl)|cooper pair|majorana|anyon|rydberg|cold atom|ultracold|"
        r"laser cooling|optical lattice|spin (?:chain|liquid|ice|wave)|tunnel(?:l)?ing|hamiltonian|"
        r"topological (?:insulator|phase|order)|two-level|coherent control|rabi|ion trap|trapped ion|"
        r"nitrogen[- ]vacancy|fermi gas|bosonic|fermionic|dirac|weyl|casimir|zeeman|lamb shift|"
        r"parametric down|fock|bell inequalit|schr.dinger|many-body|mesoscopic|nanowire|"
        r"vortex|vortices|magnon|polariton|exciton",
        re.IGNORECASE,
    ),
    "photonics": re.compile(
        r"photonic|plasmon|metasurface|metamaterial|waveguide|\blas(?:er|ing)|optical fib|frequency comb|soliton|"
        r"photodetector|photodiode|light[- ]emitting|electro[- ]optic|optoelectronic|nonlinear optic|"
        r"harmonic generation|supercontinuum|four[- ]wave|optical parametric|resonator|bragg|femtosecond|attosecond|"
        r"terahertz|modulator|optical (?:communication|amplifier|switch|cavit|antenna|tweezer)|vcsel",
        re.IGNORECASE,
    ),
    "nanofabrication": re.compile(
        r"fabricat|lithograph|nano-?imprint|etch|focused[- ]ion|atomic layer|epitax|vapou?r (?:deposition|phase)|"
        r"nanowire growth|nano-?pattern|block copolymer|self[- ]assembl|two-photon polymer|laser writing|"
        r"wafer|sputter|anodi[sz]|mask|resist\b|micromachin|clean-?room|thin[- ]film (?:growth|deposition)",
        re.IGNORECASE,
    ),
}
