POLICY ?= holomotion
MODE ?= run
export POLICY MODE
ORIN_JP5_ACTIONS ?= run record start prepare status stop policy-check retarget-check retarget-bench retarget-compare

.PHONY: $(ORIN_JP5_ACTIONS)
$(ORIN_JP5_ACTIONS):
	bash $(CURRENT)/ops/runtime/orin_jp5_session.sh $@
