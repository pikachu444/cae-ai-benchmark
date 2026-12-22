from phone32 import section


def test_preserve_each_boundary_component():
    text = "*BOUNDARY\nEDGE,1,3\nSYM,1,1\n*STEP\n"
    assert section(text, "*BOUNDARY") == "EDGE,1,3\nSYM,1,1"
