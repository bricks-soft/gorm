package gorm_test

import (
	"fmt"
	"reflect"
	"sync"
	"testing"

	"github.com/jinzhu/gorm"
)

type ModelA struct {
	gorm.Model
	Name string

	ModelCs []ModelC `gorm:"foreignkey:OtherAID"`
}

type ModelB struct {
	gorm.Model
	Name string

	ModelCs []ModelC `gorm:"foreignkey:OtherBID"`
}

type ModelC struct {
	gorm.Model
	Name string

	OtherAID uint64
	OtherA   *ModelA `gorm:"foreignkey:OtherAID"`
	OtherBID uint64
	OtherB   *ModelB `gorm:"foreignkey:OtherBID"`
}

type RequestModel struct {
	Name     string
	Children []ChildModel `gorm:"foreignkey:ParentID"`
}

type ChildModel struct {
	ID       string
	ParentID string
	Name     string
}

type ResponseModel struct {
	gorm.Model
	RequestModel
}

// This test will try to cause a race condition on the model's foreignkey metadata
func TestModelStructRaceSameModel(t *testing.T) {
	// use a WaitGroup to execute as much in-sync as possible
	// it's more likely to hit a race condition than without
	n := 32
	start := sync.WaitGroup{}
	start.Add(n)

	// use another WaitGroup to know when the test is done
	done := sync.WaitGroup{}
	done.Add(n)

	for i := 0; i < n; i++ {
		go func() {
			start.Wait()

			// call GetStructFields, this had a race condition before we fixed it
			DB.NewScope(&ModelA{}).GetStructFields()

			done.Done()
		}()

		start.Done()
	}

	done.Wait()
}

// This test will try to cause a race condition on the model's foreignkey metadata
func TestModelStructRaceDifferentModel(t *testing.T) {
	// use a WaitGroup to execute as much in-sync as possible
	// it's more likely to hit a race condition than without
	n := 32
	start := sync.WaitGroup{}
	start.Add(n)

	// use another WaitGroup to know when the test is done
	done := sync.WaitGroup{}
	done.Add(n)

	for i := 0; i < n; i++ {
		i := i
		go func() {
			start.Wait()

			// call GetStructFields, this had a race condition before we fixed it
			if i%2 == 0 {
				DB.NewScope(&ModelA{}).GetStructFields()
			} else {
				DB.NewScope(&ModelB{}).GetStructFields()
			}

			done.Done()
		}()

		start.Done()
	}

	done.Wait()
}

// RaceActor is the "far side" of the belongs_to relationships declared on
// the embedded RaceAudit struct used by the race regression test below.
type RaceActor struct {
	ID   uint
	Name string
}

// makeEmbeddedAuditUserType builds, via reflection, a fresh struct type of
// the shape:
//
//	type User_<n> struct {
//	    ID    uint
//	    Email string
//	    Audit_<n>               // embedded
//	}
//	type Audit_<n> struct {
//	    CreatedByID *uint
//	    CreatedBy   *RaceActor `gorm:"foreignkey:CreatedByID"`
//	    UpdatedByID *uint
//	    UpdatedBy   *RaceActor `gorm:"foreignkey:UpdatedByID"`
//	}
//
// Each call returns a distinct reflect.Type — so the gorm ModelStruct cache
// has no entry for it yet. That's what makes the race reliably reproducible:
// the corruption only happens on the very first concurrent build of a given
// hashKey, and reflect.StructOf gives us as many fresh hashKeys as we want.
func makeEmbeddedAuditUserType(suffix int) reflect.Type {
	actorPtr := reflect.PtrTo(reflect.TypeOf(RaceActor{}))
	uintPtr := reflect.PtrTo(reflect.TypeOf(uint(0)))

	// Several belongs_to pointers make the inner build's defer-processing
	// phase longer, which widens the race window in which a concurrent
	// outer build can observe the partial-cached Audit ModelStruct.
	auditFields := []reflect.StructField{
		{Name: "CreatedByID", Type: uintPtr},
		{Name: "CreatedBy", Type: actorPtr, Tag: `gorm:"foreignkey:CreatedByID"`},
		{Name: "UpdatedByID", Type: uintPtr},
		{Name: "UpdatedBy", Type: actorPtr, Tag: `gorm:"foreignkey:UpdatedByID"`},
		{Name: "DeletedByID", Type: uintPtr},
		{Name: "DeletedBy", Type: actorPtr, Tag: `gorm:"foreignkey:DeletedByID"`},
		{Name: "ApprovedByID", Type: uintPtr},
		{Name: "ApprovedBy", Type: actorPtr, Tag: `gorm:"foreignkey:ApprovedByID"`},
	}
	audit := reflect.StructOf(auditFields)

	return reflect.StructOf([]reflect.StructField{
		{Name: "ID", Type: reflect.TypeOf(uint(0))},
		{Name: "Email", Type: reflect.TypeOf("")},
		{Name: fmt.Sprintf("Audit_%d", suffix), Type: audit, Anonymous: true},
	})
}

var raceCheckFields = []string{"CreatedBy", "UpdatedBy", "DeletedBy", "ApprovedBy"}

// TestModelStructRaceEmbeddedBelongsTo reproduces the salzify-be failure
// where an outer struct embeds an auxiliary struct that declares belongs_to
// pointers (User embeds Audit{CreatedBy *Actor; UpdatedBy *Actor}). The
// embedded ModelStruct's deferred relationship-builders used to fire after
// the partial pointer was published to the global cache, so a concurrent
// outer-build observing the Audit's partial could clone StructFields with
// Relationship == nil and permanently cache those clones on the outer
// model. Once corrupted, preloads on CreatedBy/UpdatedBy would return
// "can't preload field CreatedBy" for the process lifetime.
//
// Each iteration uses a fresh reflect.StructOf-built type so the race is
// reliably reproducible on HEAD~1 even under a single -count run.
func TestModelStructRaceEmbeddedBelongsTo(t *testing.T) {
	const batches = 64
	const goroutines = 128

	for b := 0; b < batches; b++ {
		userType := makeEmbeddedAuditUserType(b)

		var start, done sync.WaitGroup
		start.Add(goroutines)
		done.Add(goroutines)

		for i := 0; i < goroutines; i++ {
			go func() {
				start.Wait()
				// new() a pointer to the reflectively-constructed type and
				// feed it to gorm.
				ptr := reflect.New(userType).Interface()
				DB.NewScope(ptr).GetStructFields()
				done.Done()
			}()
			start.Done()
		}
		done.Wait()

		ptr := reflect.New(userType).Interface()
		ms := DB.NewScope(ptr).GetModelStruct()
		for _, want := range raceCheckFields {
			var found *gorm.StructField
			for _, f := range ms.StructFields {
				if f.Name == want {
					found = f
					break
				}
			}
			if found == nil {
				t.Errorf("batch %d: %s field not present on outer model", b, want)
				continue
			}
			if found.Relationship == nil {
				t.Errorf("batch %d: %s.Relationship is nil — cache was corrupted by the race", b, want)
				continue
			}
			if found.Relationship.Kind != "belongs_to" {
				t.Errorf("batch %d: %s.Relationship.Kind = %q; want belongs_to", b, want, found.Relationship.Kind)
			}
		}
	}
}

func TestModelStructEmbeddedHasMany(t *testing.T) {
	fields := DB.NewScope(&ResponseModel{}).GetStructFields()

	var childrenField *gorm.StructField

	for i := 0; i < len(fields); i++ {
		field := fields[i]

		if field != nil && field.Name == "Children" {
			childrenField = field
		}
	}

	if childrenField == nil {
		t.Error("childrenField should not be nil")
		return
	}

	if childrenField.Relationship == nil {
		t.Error("childrenField.Relation should not be nil")
		return
	}

	expected := "has_many"
	actual := childrenField.Relationship.Kind

	if actual != expected {
		t.Errorf("childrenField.Relationship.Kind should be %v, but was %v", expected, actual)
	}
}
