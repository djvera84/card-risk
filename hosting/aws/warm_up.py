#!/usr/bin/python3
'''
Fill the dashboard's caches after it starts, so the first visitor does not wait for them.

The dashboard service runs this once after each start (see bootstrap.sh). It talks to the
Streamlit server on this machine in two steps:

1. Streamlit's script health check runs app.py once inside the server. That loads the applicants
   and computes the default view.
2. Streamlit's agent API sets the "Economic scenario" dropdown to each of its other options, so
   the random policies for every scenario are computed too. The agent API is experimental, so
   this step is allowed to fail: a visitor then waits a few seconds on a scenario's first use.

It uses only the standard library, so the system Python can run it.
'''

import json
import sys
import time
import urllib.error
import urllib.request

# The address can be given as an argument, to try this script against a local `make dashboard`.
SERVER_URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8501"
SCENARIO_LABEL = "Economic scenario"
SECONDS_ALLOWED = 300
START = time.monotonic()


def seconds_left():
    '''
    Seconds before this script should give up, so a stuck warm-up never blocks the service.
    :return: seconds left, as a float
    '''
    return SECONDS_ALLOWED - (time.monotonic() - START)


def call_server(path, body=None, timeout=90):
    '''
    Send one request to the Streamlit server: a GET, or a POST of JSON when a body is given.
    :param path: path on the server, e.g. "/_stcore/health"
    :param body: dict to send as JSON, or None for a GET
    :param timeout: seconds to wait for the answer
    :return: (HTTP status, response text); status 0 means the server could not be reached
    '''
    data = None if body is None else json.dumps(body).encode()
    headers = {"content-type": "application/json"}
    request = urllib.request.Request(SERVER_URL + path, data=data, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()
    except OSError as error:
        return 0, str(error)


def wait_for_server():
    '''
    Wait until the Streamlit server answers its health check.
    :return: True once it is up, False if it did not come up in a minute
    '''
    for _ in range(60):
        if call_server("/_stcore/health", timeout=3)[0] == 200:
            return True
        time.sleep(1)
    return False


def run_default_view():
    '''
    Run app.py once inside the server through the script health check.
    :return: True if the script ran without error
    '''
    for _ in range(3):
        if call_server("/_stcore/script-health-check")[0] == 200:
            return True
    return False


def interact(body):
    '''
    Make one agent API call and wait for the app to finish running. A long run answers 202;
    asking again with only the session id waits for the same run.
    :param body: dict for /_stcore/agent/interact; {} starts a session
    :return: the finished snapshot of the app, as a dict
    '''
    status, text = call_server("/_stcore/agent/interact", body)
    while status == 202 and seconds_left() > 0:
        session_id = json.loads(text).get("session_id") or body.get("session_id")
        status, text = call_server("/_stcore/agent/interact", {"session_id": session_id})
    if status != 200:
        raise RuntimeError(f"agent API answered {status}: {text[:200]}")
    return json.loads(text)


def find_selectbox(node, label):
    '''
    Find a dropdown by its label in the app's tree of elements.
    :param node: the tree, or any part of it
    :param label: the dropdown's label
    :return: the dropdown's element as a dict, or None
    '''
    if isinstance(node, dict):
        if node.get("type") == "selectbox" and (node.get("props") or {}).get("label") == label:
            return node
        node = list(node.values())
    if isinstance(node, list):
        for child in node:
            found = find_selectbox(child, label)
            if found is not None:
                return found
    return None


def run_other_scenarios():
    '''
    Choose every other option of the scenario dropdown once, which caches its random policies.
    :return: the options that were run
    '''
    snapshot = interact({})
    selectbox = find_selectbox(snapshot["tree"], SCENARIO_LABEL)
    done = []
    for option in selectbox["props"]["options"]:
        if option != selectbox["value"] and seconds_left() > 0:
            interact({"session_id": snapshot["session_id"], "widget_state": {selectbox["key"]: option}})
            done.append(option)
    return done


def main():
    if not wait_for_server():
        print("Warm-up: the dashboard did not answer; the first visitor will wait while the caches fill.")
        return
    if not run_default_view():
        print("Warm-up: the default view did not finish; the first visitor will wait while the caches fill.")
        return
    print(f"Warm-up: default view ready after {time.monotonic() - START:.0f}s.")
    try:
        done = run_other_scenarios()
        print(f"Warm-up: scenarios {', '.join(done)} ready after {time.monotonic() - START:.0f}s.")
    except Exception as error:  # the agent API is experimental; the dashboard works without this step
        print(f"Warm-up: skipped the other scenarios ({error}).")


if __name__ == "__main__":
    main()
    sys.exit(0)
