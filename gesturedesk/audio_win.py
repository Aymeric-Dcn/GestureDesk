"""Switch the default audio device on Windows (output and microphone).

Windows has no public API for this: we use the undocumented IPolicyConfig COM
interface, the same one used by SoundSwitch, EarTrumpet or AudioDeviceCmdlets.
"""
from __future__ import annotations

import sys
import time
import warnings
from ctypes import (HRESULT, POINTER, Structure, addressof, c_int, c_longlong, c_uint,
                    c_ulong, c_void_p, c_wchar_p, sizeof)

if sys.platform != "win32":
    raise ImportError("audio_win only works on Windows")

import comtypes
from comtypes import CLSCTX_ALL, COMMETHOD, COMError, GUID, IUnknown
from pycaw.pycaw import AudioUtilities

E_RENDER, E_CAPTURE = 0, 1
DEVICE_STATE_ACTIVE = 1
DEVICE_STATEMASK_ALL = 0xF
STATE_NAMES = {1: "active", 2: "disabled", 4: "not present", 8: "disconnected"}
ROLES = (0, 1, 2)  # eConsole, eMultimedia, eCommunications


class IPolicyConfig(IUnknown):
    _iid_ = GUID("{f8679f50-850a-41cf-9c72-430f290290c8}")
    # Only the vtable order matters; we only call SetDefaultEndpoint.
    _methods_ = [
        COMMETHOD([], HRESULT, "GetMixFormat", (["in"], c_wchar_p), (["in"], c_void_p)),
        COMMETHOD([], HRESULT, "GetDeviceFormat", (["in"], c_wchar_p), (["in"], c_int), (["in"], c_void_p)),
        COMMETHOD([], HRESULT, "ResetDeviceFormat", (["in"], c_wchar_p)),
        COMMETHOD([], HRESULT, "SetDeviceFormat", (["in"], c_wchar_p), (["in"], c_void_p), (["in"], c_void_p)),
        COMMETHOD([], HRESULT, "GetProcessingPeriod", (["in"], c_wchar_p), (["in"], c_int),
                  (["in"], POINTER(c_longlong)), (["in"], POINTER(c_longlong))),
        COMMETHOD([], HRESULT, "SetProcessingPeriod", (["in"], c_wchar_p), (["in"], POINTER(c_longlong))),
        COMMETHOD([], HRESULT, "GetShareMode", (["in"], c_wchar_p), (["in"], c_void_p)),
        COMMETHOD([], HRESULT, "SetShareMode", (["in"], c_wchar_p), (["in"], c_void_p)),
        COMMETHOD([], HRESULT, "GetPropertyValue", (["in"], c_wchar_p), (["in"], c_void_p), (["in"], c_void_p)),
        COMMETHOD([], HRESULT, "SetPropertyValue", (["in"], c_wchar_p), (["in"], c_void_p), (["in"], c_void_p)),
        COMMETHOD([], HRESULT, "SetDefaultEndpoint", (["in"], c_wchar_p), (["in"], c_int)),
        COMMETHOD([], HRESULT, "SetEndpointVisibility", (["in"], c_wchar_p), (["in"], c_int)),
    ]


CLSID_POLICY_CONFIG = GUID("{870af99c-171d-4f9e-af0d-e63df40c2bc9}")


def _endpoints(flow, state_mask):
    """Yields (IMMDevice, id, name, state)."""
    comtypes.CoInitialize()
    enum = AudioUtilities.GetDeviceEnumerator()
    coll = enum.EnumAudioEndpoints(flow, state_mask)
    for i in range(coll.GetCount()):
        imm = coll.Item(i)
        try:
            with warnings.catch_warnings():
                # pycaw warns about every property a disconnected device can't provide
                warnings.simplefilter("ignore", UserWarning)
                dev = AudioUtilities.CreateDevice(imm)
            yield imm, dev.id, dev.FriendlyName, imm.GetState()
        except COMError:
            continue


def list_devices(flow=E_RENDER):
    """[(id, name)] of active devices. flow: E_RENDER (output) or E_CAPTURE (microphone)."""
    return [(i, n) for _, i, n, _ in _endpoints(flow, DEVICE_STATE_ACTIVE)]


DEVICE_STATE_UNPLUGGED = 8


def list_inactive_devices(flow=E_RENDER):
    """[(name, state)] of paired but disconnected devices (e.g. Bluetooth headphones).

    Only "unplugged" endpoints: "not present" ones are old monitors / drivers and just add noise."""
    return [(n, STATE_NAMES[st]) for _, _, n, st in _endpoints(flow, DEVICE_STATE_UNPLUGGED)]


def find_device(match: str, flow=E_RENDER, exclude=()):
    """First active device whose name contains `match` (case-insensitive)."""
    m = match.lower()
    for dev_id, name in list_devices(flow):
        low = name.lower()
        if m in low and not any(x.lower() in low for x in exclude):
            return dev_id, name
    return None


def set_default(dev_id: str):
    policy = comtypes.CoCreateInstance(CLSID_POLICY_CONFIG, interface=IPolicyConfig, clsctx=CLSCTX_ALL)
    for role in ROLES:
        policy.SetDefaultEndpoint(dev_id, role)


def apply_profile(profile: dict, exclude=(), log=print):
    """profile: {output: "AirPods", input: "Arctis"} -> switches whatever is found."""
    done = []
    for key, flow in (("output", E_RENDER), ("input", E_CAPTURE)):
        match = profile.get(key)
        if not match:
            continue
        found = find_device(match, flow, exclude)
        if not found:
            log(f"[audio] no active {key} device contains '{match}' (not connected?)")
            continue
        set_default(found[0])
        done.append(found[1])
    if done:
        log(f"[audio] -> {', '.join(done)}")
    return done


# ---------------- Bluetooth connect / disconnect ----------------
# Same mechanism as the "Connect" button in Windows settings: the Bluetooth audio
# driver exposes a one-shot reconnect / disconnect KS property on the endpoint's
# topology filter (KSPROPSETID_BtAudio). No admin rights needed, the device just
# has to be paired.

class IKsControl(IUnknown):
    _iid_ = GUID("{28F54685-06FD-11D2-B27A-00A0C9223196}")
    _methods_ = [
        COMMETHOD([], HRESULT, "KsProperty", (["in"], c_void_p, "Property"), (["in"], c_ulong, "PropertyLength"),
                  (["in"], c_void_p, "PropertyData"), (["in"], c_ulong, "DataLength"),
                  (["out"], POINTER(c_ulong), "BytesReturned")),
        COMMETHOD([], HRESULT, "KsMethod", (["in"], c_void_p), (["in"], c_ulong), (["in"], c_void_p),
                  (["in"], c_ulong), (["in"], c_void_p)),
        COMMETHOD([], HRESULT, "KsEvent", (["in"], c_void_p), (["in"], c_ulong), (["in"], c_void_p),
                  (["in"], c_ulong), (["in"], c_void_p)),
    ]


class IDeviceTopology(IUnknown):
    _iid_ = GUID("{2A07407E-6497-4A18-9787-32F79BD0D98F}")


class IPart(IUnknown):
    _iid_ = GUID("{AE2DE0E4-5BCA-4F2D-AA46-5D13F8FDB3A9}")
    _methods_ = [
        COMMETHOD([], HRESULT, "GetName", (["in"], c_void_p)),
        COMMETHOD([], HRESULT, "GetLocalId", (["in"], c_void_p)),
        COMMETHOD([], HRESULT, "GetGlobalId", (["in"], c_void_p)),
        COMMETHOD([], HRESULT, "GetPartType", (["in"], c_void_p)),
        COMMETHOD([], HRESULT, "GetSubType", (["in"], c_void_p)),
        COMMETHOD([], HRESULT, "GetControlInterfaceCount", (["in"], c_void_p)),
        COMMETHOD([], HRESULT, "GetControlInterface", (["in"], c_uint), (["in"], c_void_p)),
        COMMETHOD([], HRESULT, "EnumPartsIncoming", (["in"], c_void_p)),
        COMMETHOD([], HRESULT, "EnumPartsOutgoing", (["in"], c_void_p)),
        COMMETHOD([], HRESULT, "GetTopologyObject", (["out"], POINTER(POINTER(IDeviceTopology)), "ppTopology")),
        COMMETHOD([], HRESULT, "Activate", (["in"], c_ulong, "dwClsContext"), (["in"], POINTER(GUID), "refiid"),
                  (["out"], POINTER(POINTER(IUnknown)), "ppvObject")),
        COMMETHOD([], HRESULT, "RegisterControlChangeCallback", (["in"], POINTER(GUID)), (["in"], c_void_p)),
        COMMETHOD([], HRESULT, "UnregisterControlChangeCallback", (["in"], c_void_p)),
    ]


class IConnector(IUnknown):
    _iid_ = GUID("{9c2c4058-23f5-41de-877a-df3af236a09e}")


IConnector._methods_ = [
    COMMETHOD([], HRESULT, "GetType", (["in"], c_void_p)),
    COMMETHOD([], HRESULT, "GetDataFlow", (["in"], c_void_p)),
    COMMETHOD([], HRESULT, "ConnectTo", (["in"], c_void_p)),
    COMMETHOD([], HRESULT, "Disconnect"),
    COMMETHOD([], HRESULT, "IsConnected", (["in"], c_void_p)),
    COMMETHOD([], HRESULT, "GetConnectedTo", (["out"], POINTER(POINTER(IConnector)), "ppConTo")),
    COMMETHOD([], HRESULT, "GetConnectorIdConnectedTo", (["in"], c_void_p)),
    COMMETHOD([], HRESULT, "GetDeviceIdConnectedTo", (["in"], c_void_p)),
]


IDeviceTopology._methods_ = [
    COMMETHOD([], HRESULT, "GetConnectorCount", (["out"], POINTER(c_uint), "pCount")),
    COMMETHOD([], HRESULT, "GetConnector", (["in"], c_uint, "nIndex"),
              (["out"], POINTER(POINTER(IConnector)), "ppConnector")),
    COMMETHOD([], HRESULT, "GetSubunitCount", (["in"], c_void_p)),
    COMMETHOD([], HRESULT, "GetSubunit", (["in"], c_uint), (["in"], c_void_p)),
    COMMETHOD([], HRESULT, "GetPartById", (["in"], c_uint), (["in"], c_void_p)),
    COMMETHOD([], HRESULT, "GetDeviceId", (["out"], POINTER(c_wchar_p), "ppwstrDeviceId")),
    COMMETHOD([], HRESULT, "GetSignalPath", (["in"], c_void_p), (["in"], c_void_p), (["in"], c_int),
              (["in"], c_void_p)),
]


class KSPROPERTY(Structure):
    _fields_ = [("Set", GUID), ("Id", c_ulong), ("Flags", c_ulong)]


KSPROPSETID_BT_AUDIO = GUID("{7FA06C40-B8F6-4C7E-8556-E8C33A12E54D}")
KSPROPERTY_ONESHOT_RECONNECT, KSPROPERTY_ONESHOT_DISCONNECT = 0, 1
KSPROPERTY_TYPE_GET = 1


def _ks_control(imm):
    """IKsControl of the Bluetooth KS filter behind an audio endpoint.

    endpoint -> its topology -> connector 0 -> connector it is plugged into (on the
    Bluetooth driver's filter) -> that filter's topology -> its device id ->
    IMMDevice of the filter -> Activate(IKsControl).
    (IPart::Activate only hands out control interfaces such as volume, not IKsControl.)
    """
    topo = imm.Activate(IDeviceTopology._iid_, CLSCTX_ALL, None).QueryInterface(IDeviceTopology)
    part = topo.GetConnector(0).GetConnectedTo().QueryInterface(IPart)
    filter_id = part.GetTopologyObject().GetDeviceId()
    filter_dev = AudioUtilities.GetDeviceEnumerator().GetDevice(filter_id)
    return filter_dev.Activate(IKsControl._iid_, CLSCTX_ALL, None).QueryInterface(IKsControl)


def _bt_oneshot(imm, prop_id):
    ks = _ks_control(imm)
    prop = KSPROPERTY(KSPROPSETID_BT_AUDIO, prop_id, KSPROPERTY_TYPE_GET)
    ks.KsProperty(addressof(prop), sizeof(prop), None, 0)


def _bt_command(match, prop_id, exclude=()):
    m = match.lower()
    errors = []
    for imm, _, name, _ in _endpoints(E_RENDER, DEVICE_STATEMASK_ALL):
        low = name.lower()
        if m not in low or any(x.lower() in low for x in exclude):
            continue
        try:
            _bt_oneshot(imm, prop_id)
            return name
        except (COMError, OSError, ValueError) as e:  # not a Bluetooth endpoint, driver refused...
            errors.append(f"{name}: {e}")
    if errors:
        raise RuntimeError("; ".join(errors))
    return None


def bt_connect(match, exclude=()):
    """Asks Windows to connect a paired Bluetooth audio device. Returns its name, or None if unknown."""
    return _bt_command(match, KSPROPERTY_ONESHOT_RECONNECT, exclude)


def bt_disconnect(match, exclude=()):
    """Disconnects a Bluetooth audio device (frees it for the phone). Returns its name, or None."""
    return _bt_command(match, KSPROPERTY_ONESHOT_DISCONNECT, exclude)


def wait_active(match, flow=E_RENDER, exclude=(), timeout=10.0):
    """Waits until a device matching `match` becomes active. Returns (id, name) or None."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        found = find_device(match, flow, exclude)
        if found:
            return found
        time.sleep(0.5)
    return None


# ---------------- media playback (resume after switching) ----------------
# Some players pause when the default output changes. Windows' media session API
# (the one behind the volume flyout's media controls) tells if something is
# playing and can resume it. Optional: needs the winrt-Windows.Media.Control package.

def _media(action):
    import asyncio

    from winrt.windows.media.control import \
        GlobalSystemMediaTransportControlsSessionManager as Manager

    async def run():
        session = (await Manager.request_async()).get_current_session()
        if session is None:
            return None
        if action == "status":
            return int(session.get_playback_info().playback_status) == 4  # PLAYING
        if action == "pause":
            return await session.try_pause_async()
        return await session.try_play_async()

    return asyncio.run(run())


def media_playing():
    """True / False, or None if unknown (no player, winrt not installed)."""
    try:
        return _media("status")
    except Exception:
        return None


def media_play():
    try:
        return bool(_media("play"))
    except Exception:
        return False


def media_pause():
    try:
        return bool(_media("pause"))
    except Exception:
        return False


# ---------------- master volume of the default output ----------------

def _endpoint_volume():
    from ctypes import cast

    from pycaw.pycaw import IAudioEndpointVolume
    comtypes.CoInitialize()
    dev = AudioUtilities.GetSpeakers()
    ev = getattr(dev, "EndpointVolume", None)          # recent pycaw wraps the device
    if ev is not None:
        return ev
    return cast(dev.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None), POINTER(IAudioEndpointVolume))


def get_volume() -> int:
    return round(_endpoint_volume().GetMasterVolumeLevelScalar() * 100)


def set_volume(pct: int):
    _endpoint_volume().SetMasterVolumeLevelScalar(max(0, min(100, pct)) / 100.0, None)


def set_mute(on: bool):
    _endpoint_volume().SetMute(1 if on else 0, None)
