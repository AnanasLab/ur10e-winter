"""Stationary 2F-140 transaction for the Sorbonne socket interface.

Keep the stand's chess register sequence, dwell times and stop conditions.
Re-sample a missing setting before the single POS request. Do not retry a
motion or acknowledge a persistent mismatch. No activation or fault reset.
"""


class Fingers:
    def __init__(self, interface):
        self.interface = interface
        self.SPEED = interface.SPEED
        self.sample_state = interface.sample_state

    def program(self, target, previous, release=False, resume_open=False):
        if not (0 <= target <= 255 and 0 <= previous <= 255):
            raise ValueError("Недопустимое раскрытие пальцев")
        if resume_open:
            allowed = '(socket_get_var("GTO","bb")==0 and socket_get_var("COU","bb")==0 and (socket_get_var("OBJ","bb")==0 or socket_get_var("OBJ","bb")==3))'
        elif release:
            allowed = '(socket_get_var("OBJ","bb")==3 or socket_get_var("OBJ","bb")==2)'
        else:
            allowed = 'socket_get_var("OBJ","bb")==3'
        settings = f'socket_get_var("SPE","bb")=={self.SPEED} and socket_get_var("FOR","bb")==0'
        ready = 'socket_get_var("ACT","bb")==1 and socket_get_var("STA","bb")==3 and socket_get_var("FLT","bb")==0'
        lines = f"""local p = socket_get_var("POS","bb")
if {ready} and {allowed} and norm(p-{previous})<=2:
  socket_set_var("SPE",{self.SPEED},"bb")
  socket_set_var("FOR",0,"bb")
  sleep(0.13)
  local configured = {settings}
  if not configured:
    textmsg("@_READBACK")
    sleep(0.05)
    configured = {settings} and {ready} and {allowed} and norm(socket_get_var("POS","bb")-{previous})<=2
  end
  if configured:
    textmsg("@_GO:",1)
    socket_set_var("POS",{target},"bb")
    socket_set_var("GTO",1,"bb")
    sleep(0.04)
    local i = 0
    local steady = 0
    while i<120 and steady<3:
      local m = socket_get_var("POS","bb")
      local c = socket_get_var("COU","bb")
      local o = socket_get_var("OBJ","bb")
      local f = socket_get_var("FLT","bb")
      local pre = socket_get_var("PRE","bb")
      if m<0 or m>255 or c<0 or c>255 or o<0 or o>3 or f!=0:
        socket_set_var("GTO",0,"bb")
        textmsg("@_FAIL_READ")
        steady = 3
      else:
        textmsg("@_LOAD:",m*10000+o*1000+c)
        if pre=={target} and o!=0 and i>=3:
          steady = steady + 1
        else:
          steady = 0
        end
      end
      sleep(0.04)
      i = i + 1
    end
    if steady<3:
      socket_set_var("GTO",0,"bb")
      textmsg("@_FAIL_TIMEOUT")
    end
  else:
    textmsg("@_FAIL_SETTINGS")
  end
else:
  textmsg("@_FAIL_STATE")
end""".splitlines()
        return self.interface.socket_script([*lines, *self.interface.read_lines()])

    def run_station(self, driver, joints, target, previous, release=False, resume_open=False):
        body = self.program(target, previous, release, resume_open)
        return driver.command(joints, body)
