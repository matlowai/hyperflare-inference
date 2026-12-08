------------------------- MODULE CopyEngineGate -------------------------
EXTENDS Naturals, Sequences

CONSTANTS MaxPeers, MaxOffload, MaxStreak
VARIABLE state

PeerTurn == 0
OffloadTurn == 1

Min(a, b) == IF a <= b THEN a ELSE b

Initial == [peerActive |-> 0, peerWaiting |-> 0,
            offloadActive |-> 0, offloadWaiting |-> 0,
            peerStreak |-> 0, turn |-> PeerTurn, waveRemaining |-> 0]
Init == state = Initial

CanArmOffloadWave(st) ==
    /\ st.peerActive = 0
    /\ st.turn = PeerTurn
    /\ st.offloadWaiting > 0
    /\ st.peerStreak >= MaxStreak

ArmOffloadWave(st) ==
    [st EXCEPT !.turn = OffloadTurn,
               !.waveRemaining = st.offloadWaiting,
               !.peerStreak = 0]

MaybeArmOffloadWave(st) ==
    IF CanArmOffloadWave(st) THEN ArmOffloadWave(st) ELSE st

PeerNeedsWait(st) ==
    \/ st.offloadActive > 0
    \/ /\ st.peerActive = 0
       /\ st.turn = OffloadTurn
       /\ st.waveRemaining > 0

OffloadMustWait(st) ==
    \/ st.peerActive > 0
    \/ /\ st.peerWaiting > 0
       /\ ~(st.turn = OffloadTurn /\ st.waveRemaining > 0)

TakeOffloadLease(st) ==
    IF st.turn = OffloadTurn /\ st.waveRemaining > 0
    THEN [st EXCEPT !.waveRemaining = @ - 1,
                    !.turn = IF st.waveRemaining = 1 THEN PeerTurn ELSE OffloadTurn,
                    !.offloadActive = @ + 1]
    ELSE [st EXCEPT !.offloadActive = @ + 1]

PeerEnterImmediate(before, after) ==
    LET armed == MaybeArmOffloadWave(before)
    IN /\ armed.peerActive + armed.peerWaiting < MaxPeers
       /\ ~PeerNeedsWait(armed)
       /\ after = [armed EXCEPT !.turn = PeerTurn,
                                !.peerStreak = IF armed.offloadWaiting > 0
                                               THEN Min(armed.peerStreak + 1, MaxStreak)
                                               ELSE 0,
                                !.peerActive = @ + 1]

PeerWaitStart(before, after) ==
    LET armed == MaybeArmOffloadWave(before)
    IN /\ armed.peerActive + armed.peerWaiting < MaxPeers
       /\ PeerNeedsWait(armed)
       /\ after = [armed EXCEPT !.peerWaiting = @ + 1]

PeerWakeAndEnter(before, after) ==
    /\ before.peerWaiting > 0
    /\ ~PeerNeedsWait(before)
    /\ after = [before EXCEPT !.peerWaiting = @ - 1,
                              !.turn = PeerTurn,
                              !.peerStreak = IF before.offloadWaiting > 0
                                             THEN Min(before.peerStreak + 1, MaxStreak)
                                             ELSE 0,
                              !.peerActive = @ + 1]

PeerWaitTimeout(before, after) ==
    /\ before.peerWaiting > 0
    /\ PeerNeedsWait(before)
    /\ after = [before EXCEPT !.peerWaiting = @ - 1]

PeerExit(before, after) ==
    /\ before.peerActive > 0
    /\ LET dec == [before EXCEPT !.peerActive = @ - 1]
       IN IF dec.peerActive > 0
          THEN after = dec
          ELSE IF CanArmOffloadWave(dec)
               THEN after = ArmOffloadWave(dec)
               ELSE IF dec.offloadWaiting = 0
                    THEN after = [dec EXCEPT !.peerStreak = 0,
                                             !.turn = IF dec.waveRemaining = 0
                                                      THEN PeerTurn
                                                      ELSE dec.turn]
                    ELSE after = dec

OffloadEnterImmediate(before, after) ==
    /\ before.offloadActive + before.offloadWaiting < MaxOffload
    /\ ~OffloadMustWait(before)
    /\ after = TakeOffloadLease(before)

OffloadWaitStart(before, after) ==
    /\ before.offloadActive + before.offloadWaiting < MaxOffload
    /\ OffloadMustWait(before)
    /\ after = [before EXCEPT !.offloadWaiting = @ + 1]

OffloadWakeAndEnter(before, after) ==
    /\ before.offloadWaiting > 0
    /\ ~OffloadMustWait(before)
    /\ after = TakeOffloadLease([before EXCEPT !.offloadWaiting = @ - 1])

OffloadTryReject(before, after) ==
    /\ OffloadMustWait(before)
    /\ after = before

OffloadExit(before, after) ==
    /\ before.offloadActive > 0
    /\ after = [before EXCEPT !.offloadActive = @ - 1]

Next == PeerEnterImmediate(state, state')
     \/ PeerWaitStart(state, state')
     \/ PeerWakeAndEnter(state, state')
     \/ PeerWaitTimeout(state, state')
     \/ PeerExit(state, state')
     \/ OffloadEnterImmediate(state, state')
     \/ OffloadWaitStart(state, state')
     \/ OffloadWakeAndEnter(state, state')
     \/ OffloadTryReject(state, state')
     \/ OffloadExit(state, state')

WellTyped(st) ==
    /\ st.peerActive \in 0..MaxPeers
    /\ st.peerWaiting \in 0..MaxPeers
    /\ st.peerActive + st.peerWaiting <= MaxPeers
    /\ st.offloadActive \in 0..MaxOffload
    /\ st.offloadWaiting \in 0..MaxOffload
    /\ st.offloadActive + st.offloadWaiting <= MaxOffload
    /\ st.peerStreak \in 0..MaxStreak
    /\ st.turn \in {PeerTurn, OffloadTurn}
    /\ st.waveRemaining \in 0..MaxOffload

MutualExclusionAt(st) ==
    ~(st.peerActive > 0 /\ st.offloadActive > 0)

OffloadWaveDrainableAt(st) ==
    /\ st.turn = OffloadTurn =>
        /\ st.waveRemaining > 0
        /\ st.waveRemaining <= st.offloadWaiting
        /\ st.peerActive = 0
    /\ st.turn = PeerTurn => st.waveRemaining = 0

ProgressAvailableAt(st) ==
    (st.peerWaiting > 0 \/ st.offloadWaiting > 0) =>
        \/ st.peerActive > 0
        \/ st.offloadActive > 0
        \/ (st.peerWaiting > 0 /\ ~PeerNeedsWait(st))
        \/ (st.offloadWaiting > 0 /\ ~OffloadMustWait(st))

ObservedSafe(st) ==
    /\ WellTyped(st)
    /\ MutualExclusionAt(st)
    /\ OffloadWaveDrainableAt(st)
    /\ ProgressAvailableAt(st)

TypeOK == WellTyped(state)
MutualExclusion == MutualExclusionAt(state)
OffloadWaveDrainable == OffloadWaveDrainableAt(state)
ProgressAvailable == ProgressAvailableAt(state)

Projection(st) == <<st.peerActive, st.peerWaiting,
                    st.offloadActive, st.offloadWaiting,
                    st.peerStreak, st.turn, st.waveRemaining>>

Decode(v) == [peerActive |-> v[1], peerWaiting |-> v[2],
              offloadActive |-> v[3], offloadWaiting |-> v[4],
              peerStreak |-> v[5], turn |-> v[6], waveRemaining |-> v[7]]

ObservedState(v) == Decode(v)

AllowedEdge(edge) ==
    LET before == Decode(edge[1])
        action == edge[2]
        after == Decode(edge[3])
    IN /\ Projection(before) = edge[1]
       /\ Projection(after) = edge[3]
       /\ ObservedSafe(before)
       /\ ObservedSafe(after)
       /\ CASE action[1] = 1 -> PeerEnterImmediate(before, after)
         [] action[1] = 2 -> PeerWaitStart(before, after)
         [] action[1] = 3 -> PeerWakeAndEnter(before, after)
         [] action[1] = 4 -> PeerWaitTimeout(before, after)
         [] action[1] = 5 -> PeerExit(before, after)
         [] action[1] = 6 -> OffloadEnterImmediate(before, after)
         [] action[1] = 7 -> OffloadWaitStart(before, after)
         [] action[1] = 8 -> OffloadWakeAndEnter(before, after)
         [] action[1] = 9 -> OffloadTryReject(before, after)
         [] action[1] = 10 -> OffloadExit(before, after)
         [] OTHER -> FALSE

Spec == Init /\ [][Next]_state
=============================================================================
