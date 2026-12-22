"""Run the prior paired FIG diagnostic only on the verified replacement session."""

import compare19
from context import V

if __name__ == "__main__":
    compare19.CHECK = compare19.CHECK.replace("-r19-", "-r21-")
    compare19.OUT = V / "out/review21"
    compare19.main()
