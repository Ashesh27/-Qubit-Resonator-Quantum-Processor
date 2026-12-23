import unittest

from iqm_star.cz import cz_exchange_probability, effective_cz_coupling_mhz


class CZScenarioTests(unittest.TestCase):
    def test_published_higher_photon_coupling_scaling(self):
        self.assertAlmostEqual(effective_cz_coupling_mhz(4, 2.5), 5.0)

    def test_resonant_two_pi_cz_return_and_higher_photon_leakage(self):
        p_n1 = cz_exchange_probability(1, 5.0, 0.0, 100.0)
        p_n2 = cz_exchange_probability(2, 5.0, 0.0, 100.0)
        self.assertAlmostEqual(p_n1, 0.0, places=12)
        self.assertAlmostEqual(p_n2, 0.929109, delta=1e-6)

    def test_off_resonant_exchange_is_bounded(self):
        probability = cz_exchange_probability(2, 2.5, 4.0, 100.0)
        self.assertGreaterEqual(probability, 0.0)
        self.assertLess(probability, 1.0)

    def test_invalid_zero_photon_input_is_rejected(self):
        with self.assertRaises(ValueError):
            effective_cz_coupling_mhz(0, 2.5)


if __name__ == "__main__":
    unittest.main()
