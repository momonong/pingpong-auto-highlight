import Toybox.Application.Storage;
import Toybox.Lang;
import Toybox.Test;
import Toybox.Time;
import Toybox.WatchUi;

// Simulator tests replace the BLE transport. Never send test laps to a live account.
(:test)
class SimField extends RallyField {
    var pathSent as String = "";
    var usedSavedLink as Boolean = false;
    var requestId as Number = 0;
    var sent as Dictionary = {};

    function initialize() {
        RallyField.initialize();
    }

    function send(path as String, token as String?, params as Dictionary,
                  post as Boolean, id as Number) as Void {
        pathSent = path;
        usedSavedLink = "fixture".equals(token);
        requestId = id;
        sent = params;
    }
}

(:test)
function testPersistentLink(logger as Test.Logger) as Boolean {
    Storage.clearValues();
    // Use the exact storage shape written by the first sideloaded version.
    var linked = {"token"=>"fixture", "scope"=>"alpha"} as Dictionary;
    Storage.setValue("link", linked as Storage.ValueType);
    var now = Time.now().value();
    var first = new SimField();
    first.sync(now);
    Test.assertEqual("", first.pathSent);
    first.mark(now);
    Test.assert(first.usedSavedLink);
    Test.assertEqual("/highlights/markers", first.pathSent);
    first.response(200, {"occurred_at"=>now}, first.requestId);
    first.onTimerReset();
    var next = new SimField();
    next.sync(now + 86400);
    Test.assertEqual("", next.pathSent);
    next.mark(now + 86401);
    Test.assert(next.usedSavedLink);
    Test.assertEqual("/highlights/markers", next.pathSent);
    Test.assertEqual(now + 86401, next.sent["occurred_at"] as Number);
    Storage.clearValues();
    return true;
}

(:test)
function testManualOnly(logger as Test.Logger) as Boolean {
    Storage.clearValues();
    var field = new SimField();
    field.onTimerLap2({:lapTrigger => WatchUi.DataField.LAP_TRIGGER_DISTANCE});
    field.onTimerLap2({:lapTrigger => WatchUi.DataField.LAP_TRIGGER_SESSION_END});
    Test.assert(Storage.getValue("pending") == null);
    var now = Time.now().value();
    Test.assert(field.onTimerLap2({:lapTrigger => WatchUi.DataField.LAP_TRIGGER_MANUAL}));
    field.onTimerReset();
    var times = Storage.getValue("pending") as Array<Number>;
    Test.assertEqual(1, times.size());
    Test.assert(times[0] >= now && times[0] <= now + 1);
    Test.assertEqual("/garmin/pair", field.pathSent);
    return true;
}

(:test)
function testRetry(logger as Test.Logger) as Boolean {
    Storage.clearValues();
    var now = Time.now().value();
    var field = new SimField();
    field.mark(now);
    field.response(200, {"token"=>"fixture", "code"=>"01234567"}, field.requestId);
    field.sync(now + 10);
    Test.assertEqual("/garmin/status", field.pathSent);
    field.response(200, {"state"=>"linked", "scope"=>"alpha"}, field.requestId);
    field.sync(now + 11);
    Test.assertEqual("/highlights/markers", field.pathSent);
    Test.assertEqual(now, field.sent["occurred_at"] as Number);
    field.response(-1, null, field.requestId);
    var other = new SimField();
    other.sync(now + 20);
    other.mark(now + 21);
    var stale = other.requestId;
    other.response(200, {"occurred_at"=>now+21}, stale);
    other.sync(now + 40);
    Test.assertEqual(now, other.sent["occurred_at"] as Number);
    other.response(200, {"occurred_at"=>now}, stale);
    Test.assertEqual(2, (Storage.getValue("pending") as Array).size());
    other.response(200, {"occurred_at"=>now}, other.requestId);
    other.sync(now + 41);
    Test.assertEqual(now+21, other.sent["occurred_at"] as Number);
    other.response(200, {"occurred_at"=>now+21}, other.requestId);
    Test.assertEqual(0, (Storage.getValue("pending") as Array).size());
    return true;
}

(:test)
function testRelink(logger as Test.Logger) as Boolean {
    Storage.clearValues();
    var linked = {"token"=>"fixture", "scope"=>"alpha"} as Dictionary;
    Storage.setValue("link", linked as Storage.ValueType);
    var field = new SimField();
    var now = Time.now().value();
    field.mark(now);
    field.response(401, null, field.requestId);
    field.sync(now + 10);
    field.response(200, {"token"=>"second", "code"=>"12345678"}, field.requestId);
    field.sync(now + 20);
    field.response(200, {"state"=>"linked", "scope"=>"beta"}, field.requestId);
    field.sync(now + 60);
    Test.assertEqual("/garmin/status", field.pathSent);
    Test.assertEqual(1, (Storage.getValue("pending") as Array).size());
    Storage.clearValues();
    return true;
}
