import Toybox.Application;
import Toybox.Graphics;
import Toybox.Lang;
import Toybox.WatchUi;

// Native field sizes vary between a whole round screen and a shallow row.
module RallyDisplay {
    function line(dc as Graphics.Dc, x as Number, y as Number, value as String,
                  font as Graphics.FontType, color as Graphics.ColorType) as Void {
        dc.setColor(color, Graphics.COLOR_TRANSPARENT);
        dc.drawText(x, y, font, value, Graphics.TEXT_JUSTIFY_CENTER | Graphics.TEXT_JUSTIFY_VCENTER);
    }

    function indicator(dc as Graphics.Dc, x as Number, y as Number,
                       color as Graphics.ColorType, synced as Boolean) as Void {
        dc.setColor(color, Graphics.COLOR_TRANSPARENT);
        if (synced) {
            dc.setPenWidth(5);
            dc.drawLine(x-8, y, x-2, y+6);
            dc.drawLine(x-2, y+6, x+10, y-7);
            dc.setPenWidth(1);
        } else {
            dc.fillCircle(x, y, 6);
        }
    }

    function draw(dc as Graphics.Dc, bg as Graphics.ColorType,
                  flags as WatchUi.DataField.Obscurity, state as ResourceId,
                  value as String, waiting as Number) as Void {
        var w = dc.getWidth();
        var h = dc.getHeight();
        var light = bg == Graphics.COLOR_WHITE;
        var ink = light ? 0x12241F : 0xF5FAF8;
        var accent = light ? 0x9B4A00 : 0xFFBA58;
        var good = light ? 0x00644F : 0x68EBC4;
        var muted = light ? 0x38574F : 0xBED2CC;
        var error = value.equals("!");
        var pairing = state == Rez.Strings.Pair;
        var color = (state == Rez.Strings.Ready) ? muted :
            ((state == Rez.Strings.Synced) ? good : accent);
        var title = Application.loadResource(pairing ? Rez.Strings.Pair : Rez.Strings.Marked) as String;
        var status = Application.loadResource(pairing ? Rez.Strings.EnterCode : state) as String;
        if (state == Rez.Strings.Pending) { status += " " + waiting.toString(); }

        dc.setColor(ink, bg);
        dc.clear();
        dc.setAntiAlias(true);
        var x = w / 2;
        var y = h / 2;
        var narrow = w < 260;
        // Shift toward the dial center where a round bezel obscures one side.
        if (narrow) {
            x += (flags & WatchUi.DataField.OBSCURE_LEFT) != 0 ? 15 : -15;
        }
        if (h < 300) {
            var pad = h > 170 ? 20 : 10;
            if ((flags & WatchUi.DataField.OBSCURE_TOP) != 0) { y += pad; }
            if ((flags & WatchUi.DataField.OBSCURE_BOTTOM) != 0) { y -= pad; }
        }
        if (h < 110) {
            var small = pairing ? value : (error ? status : "HC  " + value);
            if (!narrow && state == Rez.Strings.Pending) {
                var extended = small + "  " + status;
                if (dc.getTextWidthInPixels(extended, Graphics.FONT_XTINY) <= 200) {
                    small = extended;
                }
            }
            var font = dc.getTextWidthInPixels(small, Graphics.FONT_SMALL) < w - 55 ?
                Graphics.FONT_SMALL : Graphics.FONT_XTINY;
            if (dc.getTextWidthInPixels(small, font) > 205) { font = Graphics.FONT_XTINY; }
            if (!pairing && !error) {
                x += 12;
                indicator(dc, x - dc.getTextWidthInPixels(small, font) / 2 - 18, y,
                          color, state == Rez.Strings.Synced);
            }
            line(dc, x, y, small, font, pairing || error ? accent : ink);
            return;
        }

        if (h < 300) {
            var heading = error ? status : (pairing ? title : "HC  " + status);
            if (narrow && dc.getTextWidthInPixels(heading, Graphics.FONT_XTINY) > w - 40) {
                heading = pairing || state == Rez.Strings.Ready ? title : status;
            }
            line(dc, x, y - 24, heading, Graphics.FONT_XTINY, color);
            var digits = pairing || error ? Graphics.FONT_MEDIUM : Graphics.FONT_NUMBER_MILD;
            if (narrow && dc.getTextWidthInPixels(value, digits) > w - 40) {
                digits = Graphics.FONT_XTINY;
            }
            line(dc, x, y + 18, value, digits, ink);
            return;
        }

        // A small paddle and ball identify the field even before the first lap.
        var left = x - dc.getTextWidthInPixels(title, Graphics.FONT_SMALL) / 2 - 20;
        dc.setColor(accent, Graphics.COLOR_TRANSPARENT);
        dc.setPenWidth(6);
        dc.drawLine(left-12, y-91, left-2, y-101);
        dc.fillCircle(left, y-105, 12);
        dc.setColor(ink, Graphics.COLOR_TRANSPARENT);
        dc.fillCircle(left+15, y-119, 5);
        dc.setPenWidth(1);
        line(dc, x+21, y-103, title, Graphics.FONT_SMALL, ink);
        var large = pairing || error ? Graphics.FONT_LARGE : Graphics.FONT_NUMBER_THAI_HOT;
        if (dc.getTextWidthInPixels(value, large) > w-46) {
            large = pairing ? Graphics.FONT_MEDIUM : Graphics.FONT_NUMBER_MEDIUM;
        }
        line(dc, x, y-1, value, large, ink);
        var width = dc.getTextWidthInPixels(status, Graphics.FONT_TINY);
        indicator(dc, x - width/2 - 12, y+102, color, state == Rez.Strings.Synced);
        line(dc, x+11, y+102, status, Graphics.FONT_TINY, color);
    }
}
