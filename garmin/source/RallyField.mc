import Toybox.Activity;
import Toybox.Application;
import Toybox.Application.Storage;
import Toybox.Communications;
import Toybox.Graphics;
import Toybox.Lang;
import Toybox.Time;
import Toybox.WatchUi;

// The native Garmin activity owns the timer, FIT file and lap button.
class RallyField extends WatchUi.DataField {
    const HOST = "https://momonong.me/pingpong/api";
    const MAX_PENDING = 256;
    private var pending as Array<Number>;
    private var link as Dictionary;
    private var count as Number = 0;
    private var lastMark as Number = 0;
    private var failed as Boolean = false;
    private var wrongUser as Boolean = false;
    private var serial as Number = 0;
    private var inFlight as Number = 0;
    private var retryAt as Number = 0;
    private var delay as Number = 5;

    function initialize() {
        DataField.initialize();
        var saved = Storage.getValue("pending");
        pending = saved == null ? [] : (saved as Array<Number>);
        var device = Storage.getValue("link");
        link = device == null ? {} : (device as Dictionary);
    }

    function onTimerLap2(trigger as WatchUi.DataField.LapInfoType) as Boolean {
        if (trigger[:lapTrigger] == WatchUi.DataField.LAP_TRIGGER_MANUAL) {
            mark(Time.now().value());
        }
        // Suppress the legacy callback, including automatic and session-end laps.
        return true;
    }

    function onTimerReset() as Void {
        count = 0;
    }

    function mark(now as Number) as Void {
        if (now == lastMark || pending.indexOf(now) >= 0) { return; }
        if (pending.size() >= MAX_PENDING) {
            failed = true;
            return;
        }
        pending.add(now);
        try {
            Storage.setValue("pending", pending as Storage.ValueType);
        } catch (ex) {
            pending.remove(now);
            failed = true;
            return;
        }
        failed = false;
        lastMark = now;
        count++;
        sync(now);
    }

    // Run only while the data field is alive. No background service or fitness upload.
    function sync(now as Number) as Void {
        if (now < retryAt) { return; }
        var token = link["token"] as String?;
        var path = "/garmin/pair";
        var params = {} as Dictionary;
        var post = true;
        if (token != null) {
            if (link["code"] != null) {
                path = "/garmin/status";
                post = false;
            } else if (pending.size() > 0) {
                path = "/highlights/markers";
                params["occurred_at"] = pending[0];
            } else {
                return;
            }
        }
        // A missing BLE callback must not stall the queue. Ignore late responses.
        serial++;
        inFlight = serial;
        retryAt = now + 60;
        try {
            send(path, token, params, post, serial);
        } catch (ex) {
            retry(now);
        }
    }

    function send(path as String, token as String?, params as Dictionary,
                  post as Boolean, id as Number) as Void {
        var headers = {"Content-Type" => Communications.REQUEST_CONTENT_TYPE_JSON} as Dictionary;
        if (token != null) { headers["Authorization"] = "Bearer " + token; }
        Communications.makeWebRequest(HOST + path, params as Dictionary<Object, Object>, {
            :method => post ? Communications.HTTP_REQUEST_METHOD_POST :
                             Communications.HTTP_REQUEST_METHOD_GET,
            :headers => headers,
            :responseType => Communications.HTTP_RESPONSE_CONTENT_TYPE_JSON,
            :context => id
        }, method(:response));
    }

    private function retry(now as Number) as Void {
        inFlight = 0;
        retryAt = now + delay;
        if (delay < 60) { delay *= 2; }
    }

    function response(status as Number, body as Communications.ContentType?,
                      ctx as Object) as Void {
        if (ctx != inFlight || inFlight == 0) { return; }
        inFlight = 0;
        var now = Time.now().value();
        try {
            if (status == 401 && link["token"] != null) {
                saveLink({"scope" => link["scope"]});
                retryAt = now + 5;
                return;
            }
            if (status != 200 || !(body instanceof Dictionary)) {
                retry(now);
                return;
            }
            if (link["token"] == null) {
                if (!(body["token"] instanceof String) || !(body["code"] instanceof String)) {
                    retry(now);
                    return;
                }
                saveLink({"token" => body["token"], "code" => body["code"],
                          "scope" => link["scope"]});
            } else if (link["code"] != null) {
                var scope = body["scope"];
                if ("linked".equals(body["state"] as Object?) && scope instanceof String) {
                    if (pending.size() > 0 && link["scope"] != null && !scope.equals(link["scope"] as Object?)) {
                        wrongUser = true;
                        retryAt = now + 30;
                        return;
                    }
                    saveLink({"token" => link["token"], "scope" => scope});
                    wrongUser = false;
                } else if (!"pending".equals(body["state"] as Object?)) {
                    retry(now);
                    return;
                }
            } else if (pending.size() > 0 && body["occurred_at"] == pending[0]) {
                var rest = pending.slice(1, null) as Array<Number>;
                Storage.setValue("pending", rest as Storage.ValueType);
                pending = rest;
            } else {
                retry(now);
                return;
            }
        } catch (ex) {
            failed = true;
            retry(now);
            return;
        }
        delay = 5;
        retryAt = (link["code"] != null) ? now + 5 : 0;
    }

    private function saveLink(next as Dictionary) as Void {
        Storage.setValue("link", next as Storage.ValueType);
        link = next;
    }

    function compute(info as Activity.Info) as Void {
        sync(Time.now().value());
    }

    function onUpdate(dc as Graphics.Dc) as Void {
        var code = link["code"] as String?;
        var state = Rez.Strings.Ready;
        var text = count.toString();
        if (failed || wrongUser) {
            state = failed ? Rez.Strings.StorageError : Rez.Strings.WrongUser;
            text = "!";
        } else if (code != null && code.length() == 8) {
            state = Rez.Strings.Pair;
            text = code.substring(0, 4) + " " + code.substring(4, 8);
        } else if (link["token"] == null) {
            state = Rez.Strings.Connecting;
        } else if (pending.size() > 0) {
            state = Rez.Strings.Pending;
        } else if (count > 0) {
            state = Rez.Strings.Synced;
        }
        RallyDisplay.draw(dc, getBackgroundColor(), getObscurityFlags(),
                          state, text, pending.size());
    }
}
