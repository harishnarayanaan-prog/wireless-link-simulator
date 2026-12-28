"""RF link budget calculator with explicit physical units and Pydantic v2 validation."""

from __future__ import annotations

import math

from pydantic import BaseModel, Field

from wls.channels import ChannelType
from wls.modulation import ModulationScheme
from wls.theory import required_eb_n0_db

BOLTZMANN_J_PER_K = 1.380649e-23


def db_to_linear(db_val: float) -> float:
    """Convert decibel ratio to linear ratio."""
    return 10.0 ** (db_val / 10.0)


def linear_to_db(linear_val: float) -> float:
    """Convert positive linear ratio to decibels."""
    if linear_val <= 0.0:
        raise ValueError(f"linear_val must be positive, got {linear_val}")
    return 10.0 * math.log10(linear_val)


def dbm_to_watts(dbm_val: float) -> float:
    """Convert power in dBm to Watts."""
    return 10.0 ** ((dbm_val - 30.0) / 10.0)


def watts_to_dbm(watts_val: float) -> float:
    """Convert positive power in Watts to dBm."""
    if watts_val <= 0.0:
        raise ValueError(f"watts_val must be positive, got {watts_val}")
    return 10.0 * math.log10(watts_val) + 30.0


def free_space_path_loss_db(distance_km: float, frequency_mhz: float) -> float:
    """Compute Free-Space Path Loss [dB]: 20*log10(d_km) + 20*log10(f_MHz) + 32.44."""
    if distance_km <= 0.0:
        raise ValueError(f"distance_km must be positive, got {distance_km}")
    if frequency_mhz <= 0.0:
        raise ValueError(f"frequency_mhz must be positive, got {frequency_mhz}")
    return 20.0 * math.log10(distance_km) + 20.0 * math.log10(frequency_mhz) + 32.44


def thermal_noise_power_dbm(bandwidth_hz: float, temperature_k: float = 290.0) -> float:
    """Compute thermal noise floor k_B * T * B in dBm."""
    if bandwidth_hz <= 0.0:
        raise ValueError(f"bandwidth_hz must be positive, got {bandwidth_hz}")
    if temperature_k <= 0.0:
        raise ValueError(f"temperature_k must be positive, got {temperature_k}")
    watts = BOLTZMANN_J_PER_K * temperature_k * bandwidth_hz
    return watts_to_dbm(watts)


class LinkBudgetInput(BaseModel):
    """Validated inputs for an RF link budget calculation."""

    tx_power_dbm: float = Field(description="Transmitter output power [dBm]")
    tx_gain_dbi: float = Field(default=0.0, description="Transmit antenna gain [dBi]")
    tx_cable_loss_db: float = Field(default=0.0, ge=0.0, description="TX feedline loss [dB]")
    distance_km: float = Field(gt=0.0, description="Path distance [km]")
    frequency_mhz: float = Field(gt=0.0, description="Carrier frequency [MHz]")
    misc_loss_db: float = Field(default=0.0, ge=0.0, description="Additional path/fade loss [dB]")
    rx_gain_dbi: float = Field(default=0.0, description="Receive antenna gain [dBi]")
    rx_cable_loss_db: float = Field(default=0.0, ge=0.0, description="RX feedline loss [dB]")
    bandwidth_hz: float = Field(gt=0.0, description="Receiver noise bandwidth [Hz]")
    temperature_k: float = Field(default=290.0, gt=0.0, description="Noise temperature [K]")
    noise_figure_db: float = Field(default=5.0, ge=0.0, description="Receiver noise figure [dB]")
    target_ber: float = Field(default=1e-5, gt=0.0, lt=0.5, description="Target BER")
    scheme: ModulationScheme = Field(default=ModulationScheme.QPSK)
    channel: ChannelType = Field(default=ChannelType.AWGN)
    data_rate_bps: float | None = Field(
        default=None,
        gt=0.0,
        description="Information bit rate [bit/s]; defaults to k * bandwidth_hz",
    )


class LinkBudgetResult(BaseModel):
    """Computed link budget metrics with explicit units."""

    eirp_dbm: float
    fspl_db: float
    rx_power_dbm: float
    thermal_noise_dbm: float
    noise_power_dbm: float
    snr_db: float
    received_eb_n0_db: float
    required_eb_n0_db: float
    link_margin_db: float
    data_rate_bps: float


def compute_link_budget(params: LinkBudgetInput) -> LinkBudgetResult:
    """Calculate EIRP, FSPL, received power, noise floor, SNR, and link margin."""
    eirp_dbm = params.tx_power_dbm + params.tx_gain_dbi - params.tx_cable_loss_db
    fspl_db = free_space_path_loss_db(params.distance_km, params.frequency_mhz)
    rx_power_dbm = (
        eirp_dbm
        - fspl_db
        - params.misc_loss_db
        + params.rx_gain_dbi
        - params.rx_cable_loss_db
    )
    thermal_dbm = thermal_noise_power_dbm(params.bandwidth_hz, params.temperature_k)
    noise_power_dbm = thermal_dbm + params.noise_figure_db
    snr_db = rx_power_dbm - noise_power_dbm

    k = params.scheme.bits_per_symbol
    data_rate = (
        params.data_rate_bps if params.data_rate_bps is not None else k * params.bandwidth_hz
    )
    received_eb_n0_db = snr_db + 10.0 * math.log10(params.bandwidth_hz / data_rate)
    req_eb_n0_db = required_eb_n0_db(
        params.target_ber,
        scheme=params.scheme,
        channel=params.channel,
    )
    margin_db = received_eb_n0_db - req_eb_n0_db

    return LinkBudgetResult(
        eirp_dbm=eirp_dbm,
        fspl_db=fspl_db,
        rx_power_dbm=rx_power_dbm,
        thermal_noise_dbm=thermal_dbm,
        noise_power_dbm=noise_power_dbm,
        snr_db=snr_db,
        received_eb_n0_db=received_eb_n0_db,
        required_eb_n0_db=req_eb_n0_db,
        link_margin_db=margin_db,
        data_rate_bps=data_rate,
    )
