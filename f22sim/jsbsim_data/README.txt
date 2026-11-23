JSBSim data bundled for the F-22 simulator
==========================================

aircraft/f22/f22.xml   Copy of the F-22A model shipped in the pip `jsbsim` 1.3.3
                       wheel (jsbsim/aircraft/f22/f22.xml), GPL (see JSBSim project).
                       ONLY change: the four `<lag> 0 </lag>` entries of the
                       aileron/rudder/elevator/TVC actuators were changed to
                       `<lag> 100 </lag>`. With JSBSim 1.3.3, a zero-lag actuator
                       that also has a rate_limit never leaves its initial value, so
                       the stock model has dead control surfaces and tumbles.
engine/F119-PW-1.xml   Unmodified copy from the same wheel.
engine/direct.xml      Unmodified copy from the same wheel.
