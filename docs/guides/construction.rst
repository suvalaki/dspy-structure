Constructor settings and selected child strategies
=====================================================

The :doc:`../quickstart` selected implementations with no constructor arguments.
The next responsibility is to construct implementations that need settings or
other strategies. These small arithmetic stages reuse the pre-existing classes
in :download:`examples/construction.py <../../examples/construction.py>`. Each
stage creates its own registry; they teach
one rule at a time rather than reproducing every policy in the full runnable
lesson.

1. Supply constructor settings
------------------------------

``Add`` needs an ``amount`` when it is constructed, then accepts ``x`` each time
it executes:

.. literalinclude:: ../../examples/construction.py
   :pyobject: Add
   :language: python

``x`` is a runtime input from ``program(x=3)``. ``amount`` is constructor state
chosen by application code. It is not a field of the Shift execution signature,
and passing ``amount`` to Registry.build does not add it to inference inputs.
Here amount is an application setting, not an extra Optuna search parameter.

A constant can be bound directly in the adapter:

.. testcode:: constant-setting

   import optuna
   from dspy_structure import Registry
   from examples.construction import Add, Shift

   registry = Registry()
   registry.register(Shift, Add, id="add")

   @registry.adapter(Add)
   def construct_add(build):
       return Add(2)

   program = registry.build(Shift, optuna.trial.FixedTrial({"root": "add"}))
   assert program(x=3).y == 5

An application setting can instead be captured by an ordinary Python closure.
Registration still names the class; the helper below returns a configured registry,
not a factory registered as an implementation:

.. testcode:: closed-setting

   import optuna
   from dspy_structure import Registry
   from examples.construction import Add, Shift

   def configured_registry(amount):
       registry = Registry()
       registry.register(Shift, Add, id="add")

       @registry.adapter(Add)
       def construct_add(build):
           return Add(amount)

       return registry

   registry = configured_registry(4)
   program = registry.build(Shift, optuna.trial.FixedTrial({"root": "add"}))
   assert program(x=3).y == 7

For a setting supplied at each build, give the selected root adapter an explicit
parameter. The application supplies ``amount=5``; Registry.build passes it to that
adapter, and the adapter calls ``Add(5)``:

.. testcode:: root-setting

   import optuna
   from dspy_structure import Registry
   from examples.construction import Add, Shift

   registry = Registry()
   registry.register(Shift, Add, id="add")

   @registry.adapter(Add)
   def construct_add(build, amount):
       return Add(amount)

   program = registry.build(Shift, optuna.trial.FixedTrial({"root": "add"}), amount=5)
   assert program.amount == 5
   assert program(x=3).y == 8

The call chain is explicit: application build argument -> adapter parameter ->
constructor argument. Later, ``program(x=3)`` supplies a separate runtime value.
The library does not infer or filter arguments for constructors.

2. Inject a selected child strategy
-----------------------------------

Now construct ``Before``, whose runtime calculation is twice its child's result.
It receives a strategy in its constructor. Declare a ``shift`` child slot, request
that selected child with Build.child, then pass the ordinary module to Before:

.. testcode:: child-injection

   import optuna
   from dspy_structure import Registry
   from examples.construction import Add, Before, Shift, Task

   registry = Registry()
   registry.register(Shift, Add, id="add")
   registry.register(Task, Before, id="before", children={"shift": Shift})

   @registry.adapter(Add)
   def construct_add(build, amount):
       return Add(amount)

   @registry.adapter(Before)
   def construct_before(build, amount):
       strategy = build.child("shift", amount=amount)
       return Before(strategy)

   params = {"root": "before", "root::before.a:shift": "add"}
   program = registry.build(Task, optuna.trial.FixedTrial(params), amount=4)
   assert program.operation.amount == 4
   assert program(x=3).y == 14  # 2 * (3 + 4)

Registry.build selects the parent and child before construction. Build.child
constructs the already selected child; it does not sample. The declared slot is
named ``shift``, while Before stores the result under ``operation``. That wiring
comes from the adapter and class constructor, not attribute-name inference.

3. Derive child settings in the parent
--------------------------------------

Before and After can share one external build input, ``base``, while deriving
different child settings. These teaching adapters use ``base+1`` for Before and
``base*2`` for After. Both pass their calculated value to the Add adapter:

.. testcode:: parent-values

   import optuna
   from dspy_structure import Registry
   from examples.construction import Add, After, Before, Shift, Task

   registry = Registry()
   registry.register(Shift, Add, id="add")
   registry.register(Task, Before, id="before", children={"shift": Shift})
   registry.register(Task, After, id="after", children={"shift": Shift})

   @registry.adapter(Add)
   def construct_add(build, amount):
       return Add(amount)

   @registry.adapter(Before)
   def construct_before(build, base):
       return Before(build.child("shift", amount=base + 1))

   @registry.adapter(After)
   def construct_after(build, base):
       return After(build.child("shift", amount=base * 2))

   before = registry.build(Task, optuna.trial.FixedTrial({
       "root": "before", "root::before.a:shift": "add",
   }), base=3)
   after = registry.build(Task, optuna.trial.FixedTrial({
       "root": "after", "root::after.a:shift": "add",
   }), base=3)
   assert before.operation.amount == 4
   assert after.operation.amount == 6
   assert before(x=3).y == 14  # 2 * (3 + 4)
   assert after(x=3).y == 12   # (2 * 3) + 6

Here the application supplies ``base`` to Registry.build. A parent adapter derives
``amount`` and supplies it to Build.child. The child adapter receives that amount
and binds its own constructor. Runtime ``x`` enters only when the completed
program executes. No setting is recovered from a previous constructor call.

4. Adapt heterogeneous child interfaces
---------------------------------------

The Shift contract can also have implementations with different constructors:
``Add(amount)``, ``Subtract(*, delta)`` and ``make_fancy(step, limit)``, which returns
FancyShift. Their execution contract does not make those arguments interchangeable.
Each leaf therefore has an explicit adapter.

For Before, a contract fallback can supply an amount to Add or Subtract. The
Subtract adapter translates that amount into its own negative delta. FancyShift
needs two different values, so an exact-child parent adapter derives its step and
limit from the same external ``base`` input:

.. testcode:: heterogeneous-children

   import optuna
   from dspy_structure import Registry
   from examples.construction import Add, Before, FancyShift, Shift, Subtract, Task, make_fancy

   def heterogeneous_registry():
       registry = Registry()
       registry.register(Shift, Add, id="add")
       registry.register(Shift, Subtract, id="subtract")
       registry.register(Shift, FancyShift, id="fancy")
       registry.register(Task, Before, id="before", children={"shift": Shift})

       @registry.adapter(Add)
       def construct_add(build, amount):
           return Add(amount)

       @registry.adapter(Subtract)
       def construct_subtract(build, amount):
           return Subtract(delta=-amount)

       @registry.adapter(FancyShift)
       def construct_fancy(build, step, limit):
           return make_fancy(step, limit)

       @registry.adapter(Before)
       def before_fallback(build, base):
           return Before(build.child("shift", amount=base + 1))

       @registry.adapter(Before, children={"shift": FancyShift})
       def before_fancy(build, base):
           return Before(build.child("shift", step=base + 2, limit=base * 5))

       return registry

   registry = heterogeneous_registry()
   for child, expected in [("add", 14), ("subtract", 14), ("fancy", 16)]:
       params = {"root": "before", "root::before.a:shift": child}
       program = registry.build(Task, optuna.trial.FixedTrial(params), base=3)
       assert program(x=3).y == expected

The parent adapters both accept ``base``. Their child calls deliberately supply
different interfaces: ``amount`` or ``step``/``limit``. Matching chooses an adapter
from the selected child identity, not from constructor introspection.

An exact Add specialization can override the fallback too. Start with a fresh
registry because the preceding builds froze enrollment:

.. testcode:: heterogeneous-children

   registry = heterogeneous_registry()

   @registry.adapter(Before, children={"shift": Add})
   def before_add(build, base):
       return Before(build.child("shift", amount=base * 2))

   program = registry.build(Task, optuna.trial.FixedTrial({
       "root": "before", "root::before.a:shift": "add",
   }), base=3)
   assert program.operation.amount == 6
   assert program(x=3).y == 18  # 2 * (3 + 6)

The combined executable ``python -m examples.construction`` demonstrates these
ideas with both parents, default/explicit IDs and native root optimization plus
scorer-free replay. Its full registry includes additional exact policies; the
small stages above intentionally introduce them separately.

Boundaries and next steps
-------------------------

Each selected implementation needs an adapter returning its exact registered
class and nominal contract. Every declared child is consumed once. Structural
selection and adapter matching finish before implementation construction; child
arguments are then bound by ordinary Python calls. Declarations do not prove
behavioral correctness or arbitrary application wiring.

The detailed identity, matching, ambiguity and failure rules are in
:ref:`adapter-matching`. Keep the learning path focused on explicit construction:
continue with :doc:`dependencies` for shared resource objects, then
:doc:`search` to evaluate programs in native Optuna objectives.
