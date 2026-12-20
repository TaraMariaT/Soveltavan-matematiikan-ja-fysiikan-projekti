import streamlit as st
import streamlit.components.v1 as components

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import folium

from scipy.signal import butter, filtfilt

# Sivun asetukset ja aineiston lataaminen

st.set_page_config(
    page_title="Kävelyanalyysi",
    page_icon="🚶",
    layout="wide"
)

st.title("Kävelyanalyysi")

st.write(
    "Tässä sovelluksessa analysoidaan kävelymittauksen "
    "kiihtyvyys- ja GPS-dataa. Askelmäärä arvioidaan kahdella "
    "menetelmällä, minkä lisäksi lasketaan keskinopeus, "
    "kuljettu matka ja askelpituus."
)

ACCELERATION_URL = (
    "https://raw.githubusercontent.com/TaraMariaT/"
    "Soveltavan-matematiikan-ja-fysiikan-projekti/"
    "master/Data/Linear%20Acceleration.csv"
)

LOCATION_URL = (
    "https://raw.githubusercontent.com/TaraMariaT/"
    "Soveltavan-matematiikan-ja-fysiikan-projekti/"
    "master/Data/Location.csv"
)

acceleration = pd.read_csv(ACCELERATION_URL)
location = pd.read_csv(LOCATION_URL)

# Kävelymittauksen lähtötiedot

st.header("Kävelymittauksen tulokset")

time = acceleration["Time (s)"].to_numpy()
signal = acceleration["Linear Acceleration y (m/s^2)"].to_numpy()

sample_interval = np.median(np.diff(time))
fs = 1 / sample_interval

duration = time[-1] - time[0]
duration_minutes = duration / 60

st.write(
    "Analyysissä käytetään kiihtyvyyden Y-komponenttia, "
    "koska siinä kävelyrytmi erottui mittausaineistossa selkeimmin."
)

col1, col2, col3 = st.columns(3)

col1.metric("Mittauksen kesto", f"{duration_minutes:.2f} min")
col2.metric("Näytteenottotaajuus", f"{fs:.1f} Hz")
col3.metric(
    "Kiihtyvyysnäytteitä",
    f"{len(acceleration):,}".replace(",", " ")
)

# Kiihtyvyyssignaalin suodatus ja askelmäärä

st.header("Kiihtyvyyssignaalin suodatus ja askelmäärä")

cutoff = 2.0
order = 3

b, a = butter(order, cutoff, btype="low", fs=fs)
filtered_signal = filtfilt(b, a, signal)

st.caption(
    "Rajataajuutta testattiin arvoilla 2–6 Hz ja suodattimen "
    "kertalukua arvoilla 2–4. Lopulliseksi rajataajuudeksi valittiin "
    "2 Hz, koska se poisti pieniä ylimääräisiä vaihteluita säilyttäen "
    "varsinaisen kävelyrytmin. Kolmannen ja neljännen kertaluvun "
    "välillä ei ollut suurta eroa, mutta toisen kertaluvun signaalissa "
    "näkyi ylimääräistä vaihtelua minimikohtien jälkeen. "
    "Lopullisessa analyysissä käytetään kolmannen kertaluvun suodatinta."
)

# Tunnistetaan paikalliset maksimi- ja minimikohdat

acc_diff = np.diff(filtered_signal)

extrema_indices = np.where(
    acc_diff[:-1] * acc_diff[1:] < 0
)[0] + 1

extrema_count = len(extrema_indices)
steps_peak_detection = int(extrema_count / 2)

st.subheader("Askelmäärä huippujen perusteella")

st.write(
    "Suodatetusta kiihtyvyyssignaalista tunnistettiin "
    f"yhteensä {extrema_count} ääriarvokohtaa. "
    "Koska yksi askel sisältää tässä laskentatavassa sekä "
    "maksimi- että minimikohdan, ääriarvokohtien määrä jaettiin kahdella."
)

st.metric(
    "Askelmäärä huipputunnistuksen perusteella",
    f"{steps_peak_detection:,}".replace(",", " ")
)

# Suodatusparametrien vertailu

with st.expander("Suodatusparametrien vertailu"):

    st.write(
        "Alla olevissa kuvaajissa vertaillaan eri rajataajuuksien "
        "ja suodattimen kertalukujen vaikutusta samaan mittausjaksoon. "
        "Vertailussa käytetään aikaväliä 390–405 sekuntia."
    )

    st.subheader("Rajataajuuden vaikutus")

    fig, axes = plt.subplots(
        5, 1,
        figsize=(10, 7),
        sharex=True
    )

    for ax, cutoff_test in zip(axes, [2, 3, 4, 5, 6]):
        b_test, a_test = butter(
            3, cutoff_test, btype="low", fs=fs
        )

        filtered_test = filtfilt(b_test, a_test, signal)

        ax.plot(time, filtered_test, linewidth=0.8)
        ax.set_title(
            f"Rajataajuus {cutoff_test} Hz",
            fontsize=9
        )
        ax.set_xlim(390, 405)
        ax.tick_params(axis="both", labelsize=8)
        ax.grid()

    axes[-1].set_xlabel("Aika (s)")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Suodattimen kertaluvun vaikutus")

    fig, axes = plt.subplots(
        3, 1,
        figsize=(10, 4.5),
        sharex=True
    )

    for ax, order_test in zip(axes, [2, 3, 4]):
        b_test, a_test = butter(
            order_test, 2.0, btype="low", fs=fs
        )

        filtered_test = filtfilt(b_test, a_test, signal)

        ax.plot(time, filtered_test, linewidth=0.8)
        ax.set_title(
            f"Kertaluku {order_test}",
            fontsize=9
        )
        ax.set_xlim(390, 405)
        ax.tick_params(axis="both", labelsize=8)
        ax.grid()

    axes[-1].set_xlabel("Aika (s)")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# Fourier-analyysi ja toinen askelmäärän arvio

st.header("Fourier-analyysi ja toinen askelmäärän arvio")

s = signal - np.mean(signal)

N = len(s)
time_interval = np.max(time) - np.min(time)
dt = time_interval / (N - 1)

fourier = np.fft.fft(s, N)
psd = fourier * np.conj(fourier) / N
freq = np.fft.fftfreq(N, dt)

L = np.arange(1, int(np.floor(N / 2)), dtype=int)

positive_frequencies = freq[L]
positive_psd = psd[L].real

frequency_mask = (
    (positive_frequencies >= 0.5)
    & (positive_frequencies <= 4.0)
)

walking_frequencies = positive_frequencies[frequency_mask]
walking_psd = positive_psd[frequency_mask]

dominant_index = np.argmax(walking_psd)
dominant_frequency = walking_frequencies[dominant_index]

step_time = 1 / dominant_frequency
steps_fourier = time_interval * dominant_frequency

col1, col2 = st.columns(2)

col1.metric(
    "Hallitseva askeltaajuus",
    f"{dominant_frequency:.3f} Hz"
)

col2.metric(
    "Arvioitu askelaika",
    f"{step_time:.3f} s"
)

st.metric(
    "Askelmäärä Fourier-analyysin perusteella",
    f"{round(steps_fourier):,}".replace(",", " ")
)

# GPS-datan käsittely

st.header("GPS-analyysi")

st.subheader("Paikannuksen tarkkuus")

st.write(location["Horizontal Accuracy (m)"].describe())

gps_accuracy_limit = 5.0

gps_data = location.dropna(
    subset=[
        "Time (s)",
        "Latitude (°)",
        "Longitude (°)",
        "Horizontal Accuracy (m)"
    ]
).copy()

gps_data = gps_data[
    gps_data["Horizontal Accuracy (m)"] <= gps_accuracy_limit
].copy()

gps_data = gps_data.sort_values(
    "Time (s)"
).reset_index(drop=True)

st.caption(
    f"GPS-havainnoista säilytettiin ne, joiden epätarkkuus oli "
    f"enintään {gps_accuracy_limit:.1f} m. "
    f"Analyysiin jäi {len(gps_data)} havaintoa alkuperäisestä "
    f"{len(location)} havainnosta."
)

if len(gps_data) < 2:
    st.error("GPS-havaintoja ei ole riittävästi analyysiin.")
    st.stop()

# GPS-matka koordinaattien perusteella

lat = np.radians(gps_data["Latitude (°)"].to_numpy())
lon = np.radians(gps_data["Longitude (°)"].to_numpy())

dlat = np.diff(lat)
dlon = np.diff(lon)

a_haversine = (
    np.sin(dlat / 2) ** 2
    + np.cos(lat[:-1]) * np.cos(lat[1:])
    * np.sin(dlon / 2) ** 2
)

a_haversine = np.clip(a_haversine, 0, 1)

c_haversine = 2 * np.arctan2(
    np.sqrt(a_haversine),
    np.sqrt(1 - a_haversine)
)

earth_radius = 6371000
distances = earth_radius * c_haversine

gps_data["distance_calc"] = np.insert(distances, 0, 0)
gps_data["total_distance"] = gps_data["distance_calc"].cumsum()


# Nopeus GPS-koordinaateista

gps_time = gps_data["Time (s)"].to_numpy()
time_intervals = np.diff(gps_time)

calculated_speed = np.zeros(len(gps_data))

valid_intervals = time_intervals > 0
valid_indices = np.where(valid_intervals)[0] + 1

calculated_speed[valid_indices] = (
    distances[valid_intervals] / time_intervals[valid_intervals]
)

gps_data["calculated_speed"] = calculated_speed

# Keskinopeus ja matka Phyphoxin nopeustiedoista

gps_speed_data = gps_data.dropna(
    subset=["Velocity (m/s)"]
).copy()

gps_speed_time = gps_speed_data["Time (s)"].to_numpy()
gps_velocity = gps_speed_data["Velocity (m/s)"].to_numpy()

time_intervals = np.diff(gps_speed_time)

average_velocities = (
    gps_velocity[:-1] + gps_velocity[1:]
) / 2

velocity_distance = np.sum(
    average_velocities * time_intervals
)

gps_duration = gps_speed_time[-1] - gps_speed_time[0]

average_speed = velocity_distance / gps_duration
average_speed_kmh = average_speed * 3.6

gps_coordinate_distance = gps_data["total_distance"].iloc[-1]

# GPS-tulokset

st.subheader("Kävelymittauksen tulokset")

col1, col2 = st.columns(2)

with col1:
    st.metric("Keskinopeus", f"{average_speed:.2f} m/s")
    st.metric("Keskinopeus", f"{average_speed_kmh:.2f} km/h")

with col2:
    st.metric("Matka nopeustiedoista", f"{velocity_distance:.1f} m")
    st.metric("Matka GPS-koordinaateista", f"{gps_coordinate_distance:.1f} m")


# Nopeus ja kuljettu matka ajan funktiona

st.subheader("Nopeus ajan funktiona")

st.line_chart(
    gps_data,
    x="Time (s)",
    y="calculated_speed",
    x_label="Aika (s)",
    y_label="Nopeus (m/s)"
)

st.subheader("Kuljettu matka ajan funktiona")

fig, ax = plt.subplots(figsize=(10, 4))

ax.plot(
    gps_data["Time (s)"],
    gps_data["total_distance"]
)

ax.set_xlabel("Aika (s)")
ax.set_ylabel("Matka (m)")
ax.grid()

st.pyplot(fig)
plt.close(fig)

# Askelpituus ja tulosten vertailu

st.header("Askelpituus ja tulosten vertailu")

step_length_peak = velocity_distance / steps_peak_detection
step_length_fourier = velocity_distance / steps_fourier

results = pd.DataFrame({
    "Suure": [
        "Mittauksen kesto",
        "Keskinopeus",
        "Kuljettu matka",
        "Askelmäärä (huipputunnistus)",
        "Askelmäärä (Fourier-analyysi)",
        "Askelpituus (huipputunnistus)",
        "Askelpituus (Fourier-analyysi)"
    ],
    "Tulos": [
        f"{duration_minutes:.2f} min",
        f"{average_speed:.2f} m/s ({average_speed_kmh:.2f} km/h)",
        f"{velocity_distance:.1f} m",
        f"{steps_peak_detection}",
        f"{round(steps_fourier)}",
        f"{step_length_peak:.3f} m",
        f"{step_length_fourier:.3f} m"
    ]
})

st.dataframe(
    results,
    hide_index=True,
    use_container_width=True
)

# Suodatettu kiihtyvyyssignaali

st.header("Suodatetun kiihtyvyyden kuvaaja")

fig, ax = plt.subplots(figsize=(12, 4))

plot_step = max(1, int(len(time) / 1000))

ax.plot(
    time[::plot_step],
    filtered_signal[::plot_step],
    linewidth=0.7,
    color="steelblue"
)

ax.set_xlabel("Aika (s)")
ax.set_ylabel("Kiihtyvyys (m/s²)")
ax.grid(True, alpha=0.3)

plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

# Tehospektrin kuvaaja

st.header("Tehospektrin kuvaaja")

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    walking_frequencies,
    walking_psd,
    label="Tehospektri"
)

ax.scatter(
    dominant_frequency,
    walking_psd[dominant_index],
    color="red",
    label=f"Hallitseva taajuus: {dominant_frequency:.3f} Hz"
)

ax.set_title("Kiihtyvyyssignaalin tehospektri")
ax.set_xlabel("Taajuus (Hz)")
ax.set_ylabel("Teho")
ax.grid(True)
ax.legend()

st.pyplot(fig)
plt.close(fig)


# GPS-reittikartta

st.header("GPS-reitti")

map_coordinates = list(zip(
    gps_data["Latitude (°)"],
    gps_data["Longitude (°)"]
))

map_center = [
    gps_data["Latitude (°)"].mean(),
    gps_data["Longitude (°)"].mean()
]

route_map = folium.Map(
    location=map_center,
    zoom_start=15,
    tiles="OpenStreetMap"
)

folium.PolyLine(
    map_coordinates,
    color="purple",
    weight=4,
    opacity=0.8,
    tooltip="Kävelyreitti"
).add_to(route_map)

folium.Marker(
    map_coordinates[0],
    tooltip="Aloituspiste",
    icon=folium.Icon(color="green")
).add_to(route_map)

folium.Marker(
    map_coordinates[-1],
    tooltip="Lopetuspiste",
    icon=folium.Icon(color="red")
).add_to(route_map)

components.html(
    route_map._repr_html_(),
    height=550,
    scrolling=False
)


# Tulokset

st.header("Tulosten tarkastelu")

st.write(
    f"Huipputunnistuksen perusteella askelmääräksi saatiin "
    f"{steps_peak_detection} askelta ja Fourier-analyysin perusteella "
    f"{round(steps_fourier)} askelta."
)

st.write(
    f"Keskinopeudeksi saatiin {average_speed:.2f} m/s "
    f"({average_speed_kmh:.2f} km/h), ja nopeuden integroinnilla "
    f"lasketuksi kuljetuksi matkaksi {velocity_distance:.1f} metriä."
)

st.write(
    f"Askelpituudeksi arvioitiin huipputunnistuksen perusteella "
    f"{step_length_peak:.3f} metriä ja Fourier-analyysin perusteella "
    f"{step_length_fourier:.3f} metriä."
)

st.write(
    "Tarkastelin GPS-reitin alkupään havaintoja mahdollisten paikannusvirheiden "
    "varalta. Reitti vaikutti kuitenkin olevan riittävän johdonmukainen jo "
    "mittauksen alusta lähtien, joten ensimmäisiä havaintoja ei poistettu "
    "erikseen. GPS-dataa suodatettiin ilmoitetun epätarkkuuden perusteella "
    "käyttämällä 5 metrin enimmäisrajaa."
)
