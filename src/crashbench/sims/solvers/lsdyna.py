from .base import NativeCommand, setting


class LSDyna(NativeCommand):
    """Launch an SMP executable; no binary result translation or licensing setup."""
    patterns = ('d3plot*', 'd3hsp', 'glstat', 'binout*')

    def command(self, threads: int) -> list[str]:
        """Pass the input name and SMP thread count as separate arguments."""
        return [setting('lsdyna', 'ls-dyna'), f'i={self.deck.name}', f'ncpu={threads}']
