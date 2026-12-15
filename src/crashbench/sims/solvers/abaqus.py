from .base import NativeCommand, setting


class Abaqus(NativeCommand):
    """Launch a native INP job; no keyword translation or ODB extraction."""
    patterns = ('{stem}.odb', '{stem}.dat', '{stem}.sta', '{stem}.msg')

    def command(self, threads: int) -> list[str]:
        """Wait for the interactive job rather than background submission."""
        return [setting('abaqus', 'abaqus'), f'job={self.deck.stem}', f'input={self.deck.name}',
                f'cpus={threads}', 'interactive']
