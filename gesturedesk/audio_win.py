"""Switch the default audio device on Windows (output and microphone).

Windows has no public API for this: we use the undocumented IPolicyConfig COM
interface, the same one used by SoundSwitch, EarTrumpet or AudioDeviceCmdlets.
"""
from __future__ import annotations

import sys
from ctypes import HRESULT, POINTER, c_int, c_longlong, c_void_p, c_wchar_p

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
            dev = AudioUtilities.CreateDevice(imm)
            yield imm, dev.id, dev.FriendlyName, imm.GetState()
        except COMError:
            continue


def list_devices(flow=E_RENDER):
    """[(id, name)] of active devices. flow: E_RENDER (output) or E_CAPTURE (microphone)."""
    return [(i, n) for _, i, n, _ in _endpoints(flow, DEVICE_STATE_ACTIVE)]


def list_inactive_devices(flow=E_RENDER):
    """[(name, state)] of known but inactive devices (e.g. paired Bluetooth headphones)."""
    return [(n, STATE_NAMES.get(st, str(st))) for _, _, n, st in _endpoints(flow, DEVICE_STATEMASK_ALL)
            if st != DEVICE_STATE_ACTIVE]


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

